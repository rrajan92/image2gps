"""Test whether individual reference photos improve anchor shortlisting."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import torch

from image2gps.data import distance_m
from image2gps.pairs import opposite_view_pairs
from image2gps.retrieval import (
    best_view_per_anchor, candidate_spread_m, descriptor, visual_confidence, weighted_position,
)
from image2gps.train import write_predictions
from scripts.run_heading_retrieval import (
    add_retrieval_arguments, build_prototypes, cached_clean_views, cell, error_summary, image_anchor_ids,
    load_retrieval_data, retrieve_candidates, summarize,
)
from scripts.run_retrieval_gate import GateInputs, blend, cross_calibrate
from scripts.run_retrieval_positions import read_predictions


def compare_shortlists(model, features, frame, bank, image_bank, args, strength):
    baseline, heading, similarity, _, _, _ = retrieve_candidates(model, features, bank, args)
    ids, locations, _, directions = bank
    photo_ids, photo_descriptors, photo_directions = image_bank
    prototype_visual = best_view_per_anchor(similarity, ids, len(locations))
    prototype_reranked = best_view_per_anchor(similarity + strength * (heading @ directions.T), ids, len(locations))
    photo_similarity = descriptor(features, model.hidden_size) @ photo_descriptors.T
    photo_visual = best_view_per_anchor(photo_similarity, photo_ids, len(locations))
    photo_reranked = best_view_per_anchor(
        photo_similarity + strength * (heading @ photo_directions.T), photo_ids, len(locations),
    )
    variants = (
        ("prototype-control", prototype_visual, prototype_reranked),
        ("image-shortlist", photo_visual, prototype_reranked),
        ("image-shortlist-and-rank", photo_visual, photo_reranked),
        ("heading-aware-image-shortlist", photo_reranked, photo_reranked),
    )
    results = {}
    for name, shortlist_scores, reranked_scores in variants:
        candidates = shortlist_scores.topk(min(args.candidates, len(locations)), dim=1).indices
        nearby = locations[candidates]
        scores = reranked_scores.gather(1, candidates)
        reranked, weights = weighted_position(scores, nearby, args.temperature)
        # Use the same prototype-based confidence scale for all candidates.
        best_visual = prototype_visual.gather(1, candidates).amax(dim=1)
        spread = candidate_spread_m(nearby, reranked, weights, frame.scale_m)
        results[name] = (GateInputs(baseline, reranked, visual_confidence(best_visual), spread, spread), nearby)
    return results


def shortlist_metrics(nearby, samples, frame):
    candidates_by_sample = nearby.tolist() if isinstance(nearby, torch.Tensor) else nearby
    distances = [
        min(distance_m(sample.gps, frame.decode(point)) for point in candidates)
        for sample, candidates in zip(samples, candidates_by_sample)
    ]
    return {
        **error_summary(distances),
        "within_10m": sum(d <= 10 for d in distances) / len(distances),
        "within_20m": sum(d <= 20 for d in distances) / len(distances),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_retrieval_arguments(parser)
    parser.add_argument("--deployment-run", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("--output must be a new or empty directory")
    args.output.mkdir(parents=True, exist_ok=True)

    try:
        model, frame, training, validation, test, features = load_retrieval_data(args)
        settings = json.loads((args.deployment_run / "metrics.json").read_text(encoding="utf-8"))["deployment_gate"]
        args.candidates = settings["candidates"]
        args.temperature = settings["temperature"]
        photo_descriptors = descriptor(features, model.hidden_size)
        bank = build_prototypes(training, photo_descriptors, frame, args.anchor_width_m, args.heading_bins)
        photo_ids = image_anchor_ids(training, frame, args.anchor_width_m, args.heading_bins)
        photo_directions = torch.tensor([sample.heading for sample in training], dtype=features.dtype)
        image_bank = photo_ids, photo_descriptors, photo_directions
        support = Counter(cell(frame.encode(sample.gps), 20 / frame.scale_m) for sample in training)
        candidate_sets = {}
        shortlist_audit = {}
        for split, samples in (("validation", validation), ("test", test)):
            queries = cached_clean_views(model, samples, frame, args, split)
            candidate_sets[split] = compare_shortlists(
                model, queries, frame, bank, image_bank, args, settings["heading_weight"],
            )
            shortlist_audit[split] = {name: shortlist_metrics(nearby, samples, frame)
                                      for name, (_, nearby) in candidate_sets[split].items()}

        summary = []
        calibration = {}
        pairs = list(opposite_view_pairs(validation))
        for name, (val, _) in candidate_sets["validation"].items():
            local, _ = candidate_sets["test"][name]
            calibrated, _, calibration[name] = cross_calibrate(val, val.after_spread, validation, frame, args)
            fit = calibration[name]["local_test_fit"]
            test_decoded, _ = blend(local, local.after_spread, fit["radius_m"], fit["max_weight"])
            for split, samples, inputs, coordinates in (
                ("validation", validation, val, calibrated), ("test", test, local, test_decoded),
            ):
                fixed, _ = blend(inputs, inputs.after_spread, settings["radius_m"], settings["max_weight"])
                for gate, pred in (("fixed", fixed), ("cross-session", coordinates)):
                    rows, metrics = summarize(name, split, samples, pred, frame, support, pairs if split == "validation" else [])
                    if gate == "fixed" and name == "prototype-control":
                        reference = read_predictions(args.deployment_run / f"{split}_predictions.csv", samples)
                        for before, after in zip(reference, rows):
                            error = distance_m(
                                (float(before["predicted_latitude"]), float(before["predicted_longitude"])),
                                (after["predicted_latitude"], after["predicted_longitude"]),
                            )
                            if error > 0.01:
                                raise ValueError("Prototype control did not reproduce the deployed predictions")
                    folder = args.output / gate / name
                    folder.mkdir(parents=True, exist_ok=True)
                    write_predictions(folder / f"{split}_predictions.csv", rows)
                    summary.extend({"gate": gate, **metric} for metric in metrics)
        with (args.output / "summary.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
        (args.output / "shortlist_diagnostics.json").write_text(
            json.dumps({"shortlist": shortlist_audit, "calibration": calibration}, indent=2) + "\n",
            encoding="utf-8",
        )
        for row in summary:
            if row["metric"] == "gps_error_m" and row["group"] == "all":
                print(row["gate"], row["split"], row["variant"],
                      " / ".join(f"{row[metric]:.2f}" for metric in ("mean", "p50", "p90")), flush=True)
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
