"""Compare blend confidence before and after heading reranking on held-out sessions."""

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
from itertools import product
import json
import math
from statistics import fmean

import torch

from image2gps.data import distance_m
from image2gps.pairs import opposite_view_pairs
from image2gps.retrieval import blend_positions, candidate_spread_m, heading_scores, visual_confidence, weighted_position
from image2gps.train import write_predictions
from scripts.run_heading_retrieval import (
    add_retrieval_arguments, cached_clean_views, error_summary, load_retrieval_setup, retrieve_candidates, summarize,
)


@dataclass
class GateInputs:
    baseline: torch.Tensor
    retrieval: torch.Tensor
    visual_confidence: torch.Tensor
    before_spread: torch.Tensor
    after_spread: torch.Tensor


def gate_inputs(model, features, frame, bank, args):
    baseline, heading, similarity, visual_top, ids, locations = retrieve_candidates(model, features, bank, args)
    visual, visual_weights = weighted_position(visual_top, locations, args.temperature)
    scores = heading_scores(similarity, heading, bank, ids, args.heading_weight)
    reranked, reranked_weights = weighted_position(scores, locations, args.temperature)
    return GateInputs(
        baseline, reranked, visual_confidence(visual_top[:, 0]),
        candidate_spread_m(locations, visual, visual_weights, frame.scale_m),
        candidate_spread_m(locations, reranked, reranked_weights, frame.scale_m),
    )


def blend(inputs, spread, radius_m, max_weight):
    return blend_positions(inputs.baseline, inputs.retrieval, inputs.visual_confidence, spread, radius_m, max_weight)


def calibrate(inputs, spread, indices, samples, frame, default_radius):
    """Pick the lowest mean GPS error on a complete calibration session."""
    radii = sorted({20, default_radius, 60, 100, 160})
    candidates = []
    for radius, cap in product(radii, (0, 0.25, 0.5, 0.75, 1)):
        predictions, _ = blend(inputs, spread, radius, cap)
        locations = predictions[indices].tolist()
        mean = fmean(distance_m(frame.decode(point), samples[i].gps) for i, point in zip(indices, locations))
        candidates.append((mean, cap, radius))
    mean, cap, radius = min(candidates)
    return {"radius_m": radius, "max_weight": cap, "calibration_mean_m": mean, "calibration_images": len(indices)}


def cross_calibrate(inputs, spread, validation, frame, args):
    groups = defaultdict(list)
    for i, sample in enumerate(validation):
        groups[sample.recording.partition("/")[0]].append(i)
    if len(groups) < 2:
        raise ValueError("Cross-session calibration needs at least two validation photo sessions")

    positions = inputs.baseline.clone()
    weights = torch.zeros_like(spread)
    audit = {}
    for held_out, eval_indices in groups.items():
        training_indices = [i for name, group in groups.items() if name != held_out for i in group]
        config = calibrate(inputs, spread, training_indices, validation, frame, args.spread_m)
        selected, mix = blend(inputs, spread, config["radius_m"], config["max_weight"])
        positions[eval_indices] = selected[eval_indices]
        weights[eval_indices] = mix[eval_indices]
        audit[held_out] = {**config, "evaluation_images": len(eval_indices)}
    final = calibrate(inputs, spread, list(range(len(validation))), validation, frame, args.spread_m)
    return positions, weights, {"validation_fits": audit, "local_test_fit": final}


def compare(validation, test, model, frame, bank, support, args):
    val_inputs = gate_inputs(model, cached_clean_views(model, validation, frame, args, "validation"), frame, bank, args)
    test_inputs = gate_inputs(model, cached_clean_views(model, test, frame, args, "test"), frame, bank, args)
    settings = {}
    variants = [{}, {}]
    for inputs, results in zip((val_inputs, test_inputs), variants):
        results["incumbent"] = (inputs.baseline, torch.zeros_like(inputs.before_spread))
        results["retrieval-alone"] = (inputs.retrieval, torch.ones_like(inputs.before_spread))
        for stage, spread in (("visual", inputs.before_spread), ("reranked", inputs.after_spread)):
            results[f"fixed-{stage}"] = blend(inputs, spread, args.fixed_radius_m, args.fixed_max_weight)
    for stage, val_spread, test_spread in (
        ("visual", val_inputs.before_spread, test_inputs.before_spread),
        ("reranked", val_inputs.after_spread, test_inputs.after_spread),
    ):
        positions, weights, settings[stage] = cross_calibrate(val_inputs, val_spread, validation, frame, args)
        variants[0][f"calibrated-{stage}"] = (positions, weights)
        final = settings[stage]["local_test_fit"]
        variants[1][f"calibrated-{stage}"] = blend(test_inputs, test_spread, final["radius_m"], final["max_weight"])

    summary = []
    weight_audit = {}
    for split, samples, results in zip(("validation", "test"), (validation, test), variants):
        pairs = list(opposite_view_pairs(samples)) if split == "validation" else []
        worst = set()
        if split == "validation":
            baseline, _ = results["incumbent"]
            errors = [distance_m(frame.decode(point), sample.gps) for point, sample in zip(baseline.tolist(), samples)]
            worst = set(sorted(range(len(samples)), key=errors.__getitem__)[-math.ceil(len(samples) / 10):])
        weight_audit[split] = {}
        for name, (positions, weights) in results.items():
            rows, metrics = summarize(name, split, samples, positions, frame, support, pairs)
            for row, weight in zip(rows, weights.tolist()):
                row["retrieval_weight"] = weight
            destination = args.output / name
            destination.mkdir(exist_ok=True)
            write_predictions(destination / f"{split}_predictions.csv", rows)
            weight_audit[split][name] = {"active": int((weights > 0).sum()), "mean_weight": float(weights.mean())}
            if worst:
                metrics.append({
                    "variant": name, "split": split, "metric": "gps_error_m", "group": "incumbent_worst_decile",
                    **error_summary([row["error_m"] for i, row in enumerate(rows) if i in worst]),
                })
                weight_audit[split][name]["active_in_worst_decile"] = sum(rows[i]["retrieval_weight"] > 0 for i in worst)
            summary.extend(metrics)
    return summary, {
        "heading_weight": args.heading_weight,
        "fixed_gate": {"radius_m": args.fixed_radius_m, "max_weight": args.fixed_max_weight},
        "calibration": settings, "weights": weight_audit,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_retrieval_arguments(parser)
    parser.add_argument("--heading-weight", type=float, default=0.05, help="heading reranking strength (0 for visual only)")
    parser.add_argument("--fixed-radius-m", type=float, help="fixed gate radius (defaults to --spread-m)")
    parser.add_argument("--fixed-max-weight", type=float, default=0.5, help="fixed gate's maximum retrieval weight")
    args = parser.parse_args()
    if args.fixed_radius_m is None:
        args.fixed_radius_m = args.spread_m
    if not math.isfinite(args.heading_weight) or args.heading_weight < 0:
        parser.error("heading weight must be finite and nonnegative")
    if not 0 <= args.fixed_max_weight <= 1:
        parser.error("the fixed gate's maximum retrieval weight must be between 0 and 1")
    if any(not math.isfinite(x) or x <= 0 for x in (args.spread_m, args.fixed_radius_m,
                                                    args.temperature, args.anchor_width_m)):
        parser.error("retrieval scales must be positive and finite")
    if min(args.heading_bins, args.candidates, args.batch_size) < 1 or args.workers < 0:
        parser.error("invalid heading bin, candidate, batch, or worker count")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("--output must be a new or empty directory")
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        model, frame, validation, test, bank, support = load_retrieval_setup(args)
        rows, audit = compare(validation, test, model, frame, bank, support, args)
        with (args.output / "summary.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (args.output / "gate_diagnostics.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        for row in rows:
            if row["metric"] == "gps_error_m" and row["group"] == "all":
                print(f"{row['split']} {row['variant']}: " +
                      " / ".join(f"{row[metric]:.2f}" for metric in ("mean", "p50", "p90")), flush=True)
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
