"""Compare direct GPS retrieval from all training images with anchor retrieval."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from image2gps.pairs import opposite_view_pairs
from image2gps.retrieval import candidate_spread_m, descriptor, visual_confidence, weighted_position
from image2gps.train import write_predictions
from scripts.run_heading_retrieval import add_retrieval_arguments, cached_clean_views, cell, load_retrieval_data, summarize
from scripts.run_image_shortlist import shortlist_metrics
from scripts.run_retrieval_gate import GateInputs, blend, cross_calibrate


def separated_matches(scores, positions_m, count, separation_m):
    """Select the best remaining image, suppressing matches near each selected GPS point."""
    pending = scores.clone()
    indices = []
    valid = []
    for _ in range(count):
        score, index = pending.max(dim=1)
        indices.append(index)
        valid.append(torch.isfinite(score))
        distance_squared = (positions_m[None, :, :] - positions_m[index][:, None, :]).square().sum(dim=2)
        pending.masked_fill_(distance_squared <= separation_m ** 2, -torch.inf)
    return torch.stack(indices, dim=1), torch.stack(valid, dim=1)


def direct_inputs(model, features, frame, gallery, args, config):
    vectors, directions, locations = gallery
    with torch.inference_mode():
        heads = [model.predict_embeddings(batch) for batch in features.split(args.batch_size)]
        baseline = torch.cat([head["position"] for head in heads]).double()
        heading = F.normalize(torch.cat([head["heading"] for head in heads]), dim=1)
    visual = descriptor(features, model.hidden_size) @ vectors.T
    scores = visual + config["heading_weight"] * (heading @ directions.T)
    count = min(config["candidates"], len(locations))
    separated, valid = separated_matches(scores, locations * frame.scale_m, count, args.separation_m)
    candidates = {
        "visual-top5": (visual.topk(count, dim=1).indices, None),
        "heading-top5": (scores.topk(count, dim=1).indices, None),
        "heading-top5-separated": (separated, valid),
    }
    results = {}
    for name, (indices, available) in candidates.items():
        candidate_scores = scores.gather(1, indices)
        visual_scores = visual.gather(1, indices)
        if available is not None:
            candidate_scores = candidate_scores.masked_fill(~available, -torch.inf)
            visual_scores = visual_scores.masked_fill(~available, -torch.inf)
        points = locations[indices]
        center, weights = weighted_position(candidate_scores, points, config["temperature"])
        spread = candidate_spread_m(points, center, weights, frame.scale_m)
        confidence = visual_confidence(visual_scores.amax(dim=1))
        results[name] = GateInputs(baseline, center, confidence, spread, spread), points, available
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_retrieval_arguments(parser)
    parser.add_argument("--deployment-run", type=Path, required=True, help="image-shortlist submission to match for gate settings")
    parser.add_argument("--separation-m", type=float, default=5)
    args = parser.parse_args()
    if not 0 < args.separation_m < float("inf"):
        parser.error("--separation-m must be positive and finite")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("--output must be a new or empty directory")
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        config = json.loads((args.deployment_run / "metrics.json").read_text(encoding="utf-8"))["deployment_gate"]
        model, frame, train, validation, test, features = load_retrieval_data(args)
        gallery = (
            descriptor(features, model.hidden_size),
            torch.tensor([photo.heading for photo in train], dtype=features.dtype),
            torch.tensor([frame.encode(photo.gps) for photo in train], dtype=torch.float64),
        )
        support = Counter(cell(frame.encode(photo.gps), 20 / frame.scale_m) for photo in train)
        by_split = {}
        audit = {"reference_images": len(train), "shortlists": {}, "calibration": {}}
        for split, samples in (("validation", validation), ("test", test)):
            queries = cached_clean_views(model, samples, frame, args, split)
            by_split[split] = direct_inputs(model, queries, frame, gallery, args, config)
            audit["shortlists"][split] = {}
            for name, (_, points, valid) in by_split[split].items():
                eligible = points if valid is None else [row[mask].tolist() for row, mask in zip(points, valid)]
                audit["shortlists"][split][name] = shortlist_metrics(eligible, samples, frame)
                if valid is not None:
                    audit["shortlists"][split][name]["mean_candidates"] = float(valid.sum(dim=1).double().mean())
        pairs = list(opposite_view_pairs(validation))
        summary = []
        for name, (val, _, _) in by_split["validation"].items():
            local, _, _ = by_split["test"][name]
            calibrated, _, audit["calibration"][name] = cross_calibrate(val, val.after_spread, validation, frame, args)
            fit = audit["calibration"][name]["local_test_fit"]
            calibrated_test, _ = blend(local, local.after_spread, fit["radius_m"], fit["max_weight"])
            for split, samples, inputs, fitted in (
                ("validation", validation, val, calibrated), ("test", test, local, calibrated_test),
            ):
                fixed, _ = blend(inputs, inputs.after_spread, config["radius_m"], config["max_weight"])
                for gate, coordinates in (("fixed", fixed), ("cross-session", fitted)):
                    rows, metrics = summarize(name, split, samples, coordinates, frame, support,
                                              pairs if split == "validation" else [])
                    folder = args.output / gate / name
                    folder.mkdir(parents=True, exist_ok=True)
                    write_predictions(folder / f"{split}_predictions.csv", rows)
                    summary.extend({"gate": gate, **row} for row in metrics)
        with (args.output / "summary.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
        (args.output / "diagnostics.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        for row in summary:
            if row["metric"] == "gps_error_m" and row["group"] == "all":
                print(row["gate"], row["split"], row["variant"],
                      " / ".join(f"{row[metric]:.2f}" for metric in ("mean", "p50", "p90")), flush=True)
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
