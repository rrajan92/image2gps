"""Compare heading-aware patch retrieval variants against the deployed model."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from image2gps.data import distance_m
from image2gps.pairs import opposite_view_pairs
from image2gps.retrieval import descriptor, heading_scores, patch_reference_ids, patch_similarity, weighted_position
from image2gps.train import write_predictions
from scripts.multiview_patch_scores import multiview_patch_scores
from scripts.run_heading_retrieval import (
    add_retrieval_arguments, build_prototypes, cached_clean_views, cell, error_summary,
    group_training_views, image_anchor_ids, load_retrieval_data, retrieve_candidates, summarize,
)
from scripts.run_patch_reranking import patch_feature_model
from scripts.run_retrieval_positions import read_predictions


def horizontal_prior(query_heading, reference_headings):
    query_yaw = torch.atan2(*query_heading.unbind(dim=-1))[:, None]
    reference_yaw = torch.atan2(*reference_headings.unbind(dim=-1))
    # A reference camera turned right sees the same landmark farther left.
    delta = query_yaw - reference_yaw
    degrees = torch.rad2deg(torch.atan2(delta.sin(), delta.cos()))
    return (degrees / 20).clamp(-2, 2)


def shifted_patch_scores(query, references, shifts):
    axis = torch.arange(4, dtype=query.dtype, device=query.device)
    rows, cols = torch.cartesian_prod(axis, axis).T
    vertical = (rows[None, :] - rows[:, None]).abs()
    horizontal = cols[None, :] - cols[:, None]
    penalty = vertical + (horizontal - shifts[:, None, None]).abs()
    cosine = torch.einsum("bpd,bkrd->bkpr", query, references)
    local = cosine[:, :, None] - 0.025 * penalty
    forward = local.amax(dim=-1).topk(8, dim=-1).values.mean(dim=-1)
    reverse = local.amax(dim=-2).topk(8, dim=-1).values.mean(dim=-1)
    return (forward + reverse) / 2


def alignment_scores(patches, train_patches, refs, heading, train_headings, recorded, incumbent):
    shifts = patches.new_tensor([-2, -1, -0.5, 0, 0.5, 1, 2])
    alternatives = torch.cat([shifted_patch_scores(q, train_patches[r], shifts)
                              for q, r in zip(patches.split(32), refs.split(32))])
    torch.testing.assert_close(incumbent, alternatives[:, :, 3])
    priors = {"patch-only-regularized": torch.zeros_like(incumbent),
              "predicted-yaw": horizontal_prior(heading, train_headings[refs])}
    if recorded is not None:
        priors["recorded-yaw"] = horizontal_prior(recorded, train_headings[refs])
    variants = {"patch-only": alternatives.amax(dim=-1)}
    for name, prior in priors.items():
        variants[name] = (alternatives - 0.015 * (shifts - prior.unsqueeze(-1)).abs()).amax(dim=-1)
    return variants


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_retrieval_arguments(parser)
    parser.add_argument("--deployment-run", type=Path, required=True)
    parser.add_argument("--multi-view", action="store_true", help="test multiple references from distinct heading bins")
    args = parser.parse_args()
    config = json.loads((args.deployment_run / "metrics.json").read_text(encoding="utf-8"))["deployment_gate"]
    if not config.get("patch_weight"):
        parser.error("--deployment-run must identify the patch reranking submission")
    args.candidates = config["candidates"]
    args.temperature = config["temperature"]
    model, frame, train, val, test, pooled_train = load_retrieval_data(args)
    spatial = patch_feature_model(model)
    width = spatial.spatial_base_width
    train_spatial = cached_clean_views(spatial, train, frame, args, "training")
    if not torch.equal(train_spatial[:, :width], pooled_train):
        raise ValueError("The spatial and pooled training caches do not match")
    train_descriptors = descriptor(pooled_train, model.hidden_size)
    train_patches = F.normalize(train_spatial[:, width:].reshape(-1, 16, model.hidden_size), dim=-1)
    bank = build_prototypes(train, train_descriptors, frame, args.anchor_width_m, args.heading_bins)
    train_ids = image_anchor_ids(train, frame, args.anchor_width_m, args.heading_bins)
    train_headings = torch.tensor([sample.heading for sample in train], dtype=pooled_train.dtype)
    if args.multi_view:
        _, _, directional_groups = group_training_views(train, frame, args.anchor_width_m, args.heading_bins)
        image_bins = torch.empty_like(train_ids)
        for (_, heading_bin), indices in directional_groups.items():
            image_bins[indices] = heading_bin
    support = Counter(cell(frame.encode(sample.gps), 20 / frame.scale_m) for sample in train)
    args.output.mkdir(parents=True, exist_ok=False)
    summary = []
    diagnostics = {}
    for split, samples in (("validation", val), ("test", test)):
        features = cached_clean_views(spatial, samples, frame, args, split)
        baseline, heading, similarity, _, ids, points = retrieve_candidates(model, features[:, :width], bank, args)
        scores = heading_scores(similarity, heading, bank, ids, config["heading_weight"])
        query = descriptor(features[:, :width], model.hidden_size)
        refs = patch_reference_ids(query, heading, ids,
                                   train_ids, train_descriptors, train_headings, config["heading_weight"])
        patches = F.normalize(features[:, width:].reshape(-1, 16, model.hidden_size), dim=-1)
        incumbent = torch.cat([patch_similarity(q, train_patches[r])
                               for q, r in zip(patches.split(32), refs.split(32))])
        groups = defaultdict(list)
        for i, sample in enumerate(samples):
            groups[sample.recording.partition("/")[0] or split].append(i)
        pairs = []
        recorded = None
        diagnostics[split] = {}
        if split == "validation":
            recorded = torch.tensor([sample.heading for sample in samples], dtype=heading.dtype)
            yaw_errors = torch.rad2deg((heading * recorded).sum(dim=-1).clamp(-1, 1).acos()).tolist()
            diagnostics[split]["heading_error_deg"] = error_summary(yaw_errors)
            pairs = list(opposite_view_pairs(samples))
        patch_weight = config["patch_weight"]
        variants = {"incumbent": patch_weight * incumbent}
        if args.multi_view:
            variants.update(multiview_patch_scores(
                patches, train_patches, query @ train_descriptors.T, heading @ train_headings.T,
                ids, train_ids, image_bins, refs, config["heading_weight"], patch_weight,
            ))
        else:
            aligned = alignment_scores(patches, train_patches, refs, heading, train_headings, recorded, incumbent)
            variants.update({name: patch_weight * values for name, values in aligned.items()})
        saved = read_predictions(args.deployment_run / f"{split}_predictions.csv", samples)
        blend = torch.tensor([float(row["retrieval_weight"]) for row in saved], dtype=torch.float64)
        candidate_errors = [[distance_m(sample.gps, frame.decode(point)) for point in shortlist]
                            for sample, shortlist in zip(samples, points.tolist())]
        nearest = [min(errors) for errors in candidate_errors]
        diagnostics[split]["shortlist_within_20m"] = sum(error <= 20 for error in nearest) / len(nearest)
        for name, patch_scores in variants.items():
            reranked = scores + patch_scores
            location, _ = weighted_position(reranked, points, args.temperature)
            positions = baseline.lerp(location, blend[:, None])
            rows, metrics = summarize(name, split, samples, positions, frame, support, pairs)
            if name == "incumbent" and any(distance_m(
                (float(old["predicted_latitude"]), float(old["predicted_longitude"])),
                (new["predicted_latitude"], new["predicted_longitude"]),
            ) > 0.01 for old, new in zip(saved, rows)):
                raise ValueError("Incumbent results differ from the exported submission")
            write_predictions(args.output / f"{split}_{name}.csv", rows)
            winners = [errors[i] for errors, i in zip(candidate_errors, reranked.argmax(dim=1).tolist())]
            diagnostics[split][name] = {
                "top_anchor_within_20m": sum(error <= 20 for error in winners) / len(winners),
                "sessions": {group: error_summary([rows[i]["error_m"] for i in members])
                             for group, members in groups.items()},
            }
            summary.extend(metrics)
            overall = next(row for row in metrics if row["metric"] == "gps_error_m" and row["group"] == "all")
            print(split, name, " / ".join(f"{overall[k]:.2f}" for k in ("mean", "p50", "p90")), flush=True)
    with (args.output / "summary.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    (args.output / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
