"""Test fine GPS coordinates within the existing retrieval shortlist."""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

import torch

from image2gps.data import distance_m
from image2gps.pairs import opposite_view_pairs
from image2gps.retrieval import candidate_spread_m, descriptor, visual_confidence, weighted_position
from image2gps.train import write_predictions
from scripts.run_heading_retrieval import (
    add_retrieval_arguments, build_prototypes, cached_clean_views, cell, group_training_views,
    load_retrieval_data, retrieve_candidates, summarize,
)


def read_predictions(path, samples):
    with path.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    expected = [(s.name, s.gps) for s in samples]
    labels = [(r["image"], (float(r["latitude"]), float(r["longitude"]))) for r in rows]
    if labels != expected:
        raise ValueError(f"Predictions have a different image order or different labels: {path}")
    return rows


def compare_positions(model, features, bank, training_views, args, heading_strength):
    positions, directions, descriptors, members, bin_positions = training_views
    baseline, heading, scores, visual_top, anchors, anchor_locations = retrieve_candidates(model, features, bank, args)

    # The shortlist, reranked anchor scores, and across-anchor weights stay fixed.
    reranked = scores + heading_strength * (heading @ bank[3].T)
    eligible_prototypes = bank[0][None, None, :] == anchors[:, :, None]
    anchor_scores, winner = reranked[:, None, :].masked_fill(~eligible_prototypes, -torch.inf).max(dim=2)
    incumbent, weights = weighted_position(anchor_scores, anchor_locations, args.temperature)
    member_ids = members[anchors]
    image_scores = descriptor(features, model.hidden_size) @ descriptors.T + heading_strength * (heading @ directions.T)
    shortlisted = image_scores.gather(1, member_ids.flatten(1).clamp_min(0)).reshape(member_ids.shape)
    within_scores, indices = shortlisted.masked_fill(member_ids < 0, -torch.inf).topk(
        min(3, member_ids.shape[-1]), dim=2,
    )
    within_locations = positions[member_ids.gather(2, indices).clamp_min(0)]
    within_weights = (within_scores / args.temperature).softmax(dim=2)
    variants = {
        "anchor-mean": incumbent,
        "directional-mean": (bin_positions[winner] * weights[:, :, None]).sum(dim=1),
        "best-training-point": (within_locations[:, :, 0] * weights[:, :, None]).sum(dim=1),
        "top3-training-points": (
            (within_locations * within_weights[:, :, :, None]).sum(dim=2) * weights[:, :, None]
        ).sum(dim=1),
    }
    return baseline, variants, anchor_locations, weights, visual_confidence(visual_top[:, 0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_retrieval_arguments(parser)
    parser.add_argument("--gate-run", type=Path, required=True)
    parser.add_argument("--deployment-run", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("--output must be a new or empty directory")
    if (not math.isfinite(args.anchor_width_m) or args.anchor_width_m <= 0
            or min(args.candidates, args.heading_bins, args.batch_size) < 1 or args.workers < 0):
        parser.error("invalid retrieval or cache options")
    args.output.mkdir(parents=True, exist_ok=True)

    try:
        model, frame, train, validation, test, features = load_retrieval_data(args)
        settings = json.loads((args.deployment_run / "metrics.json").read_text(encoding="utf-8"))["deployment_gate"]
        args.candidates = settings["candidates"]
        args.temperature = settings["temperature"]
        heading_strength = settings["heading_weight"]
        descriptors = descriptor(features, model.hidden_size)
        bank = build_prototypes(train, descriptors, frame, args.anchor_width_m, args.heading_bins)
        positions, groups, bins = group_training_views(train, frame, args.anchor_width_m, args.heading_bins)
        if len(bank[1]) != settings["anchors"] or len(bank[2]) != settings["prototypes"]:
            raise ValueError("Prototype bank differs from the deployed version")
        lists = [torch.tensor(indices) for indices in groups.values()]
        members = torch.nn.utils.rnn.pad_sequence(lists, batch_first=True, padding_value=-1)
        directions = torch.tensor([s.heading for s in train], dtype=features.dtype)
        bin_positions = torch.stack([positions[indices].mean(dim=0) for indices in bins.values()])
        training_views = positions, directions, descriptors, members, bin_positions
        support = Counter(cell(frame.encode(sample.gps), 20 / frame.scale_m) for sample in train)

        summary = []
        for split, samples in (("validation", validation), ("test", test)):
            queries = cached_clean_views(model, samples, frame, args, split)
            baseline, variants, anchors, anchor_weights, confidence = compare_positions(
                model, queries, bank, training_views, args, heading_strength,
            )
            pairs = list(opposite_view_pairs(samples)) if split == "validation" else []
            spread = candidate_spread_m(anchors, variants["anchor-mean"], anchor_weights, frame.scale_m)
            fixed_weight = settings["max_weight"] * confidence * (1 - spread / settings["radius_m"]).clamp(0, 1)
            for regime, ref in (("fixed", args.deployment_run), ("cross-session", args.gate_run / "calibrated-reranked")):
                reference_rows = read_predictions(ref / f"{split}_predictions.csv", samples)
                weights = torch.tensor([float(row["retrieval_weight"]) for row in reference_rows], dtype=torch.float64)
                if regime == "fixed":
                    torch.testing.assert_close(fixed_weight, weights, atol=1e-6, rtol=0)
                for name, estimates in variants.items():
                    blended = baseline.lerp(estimates, weights[:, None])
                    rows, measures = summarize(name, split, samples, blended, frame, support, pairs)
                    if name == "anchor-mean" and any(distance_m(
                        (float(old["predicted_latitude"]), float(old["predicted_longitude"])),
                        (new["predicted_latitude"], new["predicted_longitude"]),
                    ) > 0.01 for old, new in zip(reference_rows, rows)):
                        raise ValueError("Anchor-mean control did not reproduce the saved retrieval predictions")
                    folder = args.output / regime / name
                    folder.mkdir(parents=True, exist_ok=True)
                    write_predictions(folder / f"{split}_predictions.csv", rows)
                    summary.extend({"gate": regime, **metric} for metric in measures)
        with (args.output / "summary.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
        for row in summary:
            if row["metric"] == "gps_error_m" and row["group"] == "all":
                print(row["gate"], row["split"], row["variant"],
                      " / ".join(f"{row[metric]:.2f}" for metric in ("mean", "p50", "p90")), flush=True)
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
