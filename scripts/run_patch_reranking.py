"""Rerank the deployed five-anchor shortlist with local DINO patch matches."""

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from image2gps.data import distance_m
from image2gps.model import make_dinov2_model
from image2gps.pairs import opposite_view_pairs
from image2gps.retrieval import descriptor, heading_scores, patch_reference_ids, patch_similarity, weighted_position
from image2gps.train import write_predictions
from scripts.run_heading_retrieval import (
    add_retrieval_arguments, build_prototypes, cached_clean_views, cell, error_summary, image_anchor_ids,
    load_retrieval_data, retrieve_candidates, summarize,
)
from scripts.run_retrieval_positions import read_predictions


def patch_feature_model(model):
    spatial = make_dinov2_model(
        config=model.backbone.config.to_dict(), pooling=model.pooling, zone_grid=model.zone_grid,
        contiguous_pooling=model.contiguous_pooling, patch_features=True,
    ).eval()
    spatial.load_state_dict(model.state_dict(), strict=True)
    return spatial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_retrieval_arguments(parser)
    parser.add_argument("--deployment-run", type=Path, required=True, help="original prototype-based submission")
    parser.add_argument("--patch-weights", nargs="+", type=float, default=(0, 0.05, 0.10, 0.20))
    args = parser.parse_args()
    if any(not math.isfinite(w) or w < 0 for w in args.patch_weights) or len(set(args.patch_weights)) != len(args.patch_weights):
        parser.error("patch weights must be distinct, finite, and nonnegative")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("--output must be a new or empty directory")
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        config = json.loads((args.deployment_run / "metrics.json").read_text(encoding="utf-8"))["deployment_gate"]
        if config.get("images"):
            raise ValueError("Use the deployed prototype shortlist as the reference")
        args.candidates = config["candidates"]
        args.temperature = config["temperature"]
        model, frame, train, val, test, pooled_train = load_retrieval_data(args)
        spatial = patch_feature_model(model)
        width = spatial.spatial_base_width
        train_spatial = cached_clean_views(spatial, train, frame, args, "training")
        if not torch.equal(train_spatial[:, :width], pooled_train):
            raise ValueError("The spatial and pooled training caches do not match")
        train_descriptors = descriptor(pooled_train, model.hidden_size)
        train_patches = F.normalize(train_spatial[:, width:].reshape(-1, 16, model.hidden_size), dim=2)
        bank = build_prototypes(train, train_descriptors, frame, args.anchor_width_m, args.heading_bins)
        train_ids = image_anchor_ids(train, frame, args.anchor_width_m, args.heading_bins)
        train_headings = torch.tensor([sample.heading for sample in train], dtype=pooled_train.dtype)
        support = Counter(cell(frame.encode(sample.gps), 20 / frame.scale_m) for sample in train)
        summary = []
        diagnostics = {}
        for split, samples in (("validation", val), ("test", test)):
            features = cached_clean_views(spatial, samples, frame, args, split)
            baseline, heading, similarity, _, ids, points = retrieve_candidates(model, features[:, :width], bank, args)
            scores = heading_scores(similarity, heading, bank, ids, config["heading_weight"])
            reference_ids = patch_reference_ids(
                descriptor(features[:, :width], model.hidden_size), heading, ids, train_ids, train_descriptors,
                train_headings, config["heading_weight"],
            )
            query_patches = F.normalize(features[:, width:].reshape(-1, 16, model.hidden_size), dim=2)
            patch_scores = torch.cat([
                patch_similarity(q, train_patches[refs])
                for q, refs in zip(query_patches.split(32), reference_ids.split(32))
            ])
            saved = read_predictions(args.deployment_run / f"{split}_predictions.csv", samples)
            blend_weight = torch.tensor([float(row["retrieval_weight"]) for row in saved], dtype=torch.float64)
            groups = defaultdict(list)
            for i, sample in enumerate(samples):
                groups[sample.recording.partition("/")[0] or split].append(i)
            worst = sorted(range(len(samples)), key=lambda i: float(saved[i]["error_m"]))[-math.ceil(len(samples) / 10):]
            pairs = list(opposite_view_pairs(samples)) if split == "validation" else []
            diagnostics[split] = {}
            for strength in args.patch_weights:
                name = f"patch-{strength:g}"
                reranked = scores + strength * patch_scores
                location, _ = weighted_position(reranked, points, args.temperature)
                positions = baseline.lerp(location, blend_weight[:, None])
                rows, metrics = summarize(name, split, samples, positions, frame, support, pairs)
                if strength == 0 and any(distance_m(
                    (float(old["predicted_latitude"]), float(old["predicted_longitude"])),
                    (new["predicted_latitude"], new["predicted_longitude"]),
                ) > 0.01 for old, new in zip(saved, rows)):
                    raise ValueError("Zero patch weight did not reproduce the deployed predictions")
                destination = args.output / name
                destination.mkdir(exist_ok=True)
                write_predictions(destination / f"{split}_predictions.csv", rows)
                errors = [row["error_m"] for row in rows]
                winners = points[torch.arange(len(samples)), reranked.argmax(dim=1)]
                nearest_errors = [distance_m(sample.gps, frame.decode(point)) for sample, point in zip(samples, winners.tolist())]
                diagnostics[split][name] = {
                    "top_anchor": error_summary(nearest_errors),
                    "top_anchor_within_20m": sum(error <= 20 for error in nearest_errors) / len(nearest_errors),
                    "sessions": {key: error_summary([errors[i] for i in members]) for key, members in groups.items()},
                    "incumbent_worst_decile": error_summary([errors[i] for i in worst]),
                }
                summary.extend(metrics)
        with (args.output / "summary.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
        (args.output / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8")
        for row in summary:
            if row["metric"] == "gps_error_m" and row["group"] == "all":
                print(row["split"], row["variant"], " / ".join(f"{row[k]:.2f}" for k in ("mean", "p50", "p90")), flush=True)
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
