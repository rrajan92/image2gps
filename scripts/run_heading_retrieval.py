"""Test visual retrieval with predicted or oracle heading on frozen image features."""

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import fmean, median, quantiles

import torch
from torch.nn import functional as F

from image2gps.data import GPSFrame, distance_m, read_manifest, split_training
from image2gps.features import cache_path
from image2gps.pairs import opposite_view_pairs
from image2gps.retrieval import (
    candidate_spread_m, descriptor, heading_scores, visual_candidates, visual_confidence, weighted_position,
)
from image2gps.train import make_loader, write_predictions
from submission.verify_submission import reference_model


def cached_clean_views(model, samples, frame, args, split, *, all_views=False):
    clean = make_loader(samples, frame, args, torch.device("cpu"))
    loaders = (clean,)
    if split == "training":
        augmented = make_loader(samples, frame, args, torch.device("cpu"), training=True)
        loaders = (clean, augmented, augmented)
    path = cache_path(model, loaders, args, torch.device(args.cache_device), split)
    if not path.is_file():
        raise ValueError(f"Missing frozen feature cache: {path}")
    views = torch.load(path, map_location="cpu", weights_only=True)
    width = getattr(model, "embedding_width", 6 * model.hidden_size)
    if views.shape != (len(loaders), len(samples), width):
        raise ValueError(f"Unexpected feature shape in {path}")
    print(f"Reused {split} cache with {len(samples)} images", flush=True)
    return views if all_views else views[0]


def cell(position, width):
    return tuple(math.floor(axis / width) for axis in position)


def group_training_views(samples, frame, width_m, heading_bins):
    anchor_width = width_m / frame.scale_m
    anchors = {}
    anchor_members = defaultdict(list)
    groups = defaultdict(list)
    positions = torch.tensor([frame.encode(sample.gps) for sample in samples], dtype=torch.float64)
    for i, sample in enumerate(samples):
        tile = cell(positions[i].tolist(), anchor_width)
        anchor = anchors.setdefault(tile, len(anchors))
        angle = math.atan2(*sample.heading)
        heading_bin = math.floor(angle * heading_bins / math.tau + 0.5) % heading_bins
        groups[anchor, heading_bin].append(i)
        anchor_members[anchor].append(i)
    return positions, anchor_members, groups


def build_prototypes(samples, features, frame, width_m, heading_bins):
    positions, anchor_members, groups = group_training_views(samples, frame, width_m, heading_bins)
    directions = torch.tensor([sample.heading for sample in samples], dtype=features.dtype)
    anchor_ids = torch.tensor([anchor for anchor, _ in groups])
    anchor_locations = torch.stack([positions[indices].mean(dim=0) for indices in anchor_members.values()])
    prototypes = F.normalize(torch.stack([features[indices].mean(dim=0) for indices in groups.values()]), dim=1)
    headings = F.normalize(torch.stack([directions[indices].mean(dim=0) for indices in groups.values()]), dim=1)
    return anchor_ids, anchor_locations, prototypes, headings


def image_anchor_ids(samples, frame, width_m, heading_bins):
    _, anchors, _ = group_training_views(samples, frame, width_m, heading_bins)
    ids = torch.empty(len(samples), dtype=torch.long)
    for anchor, indices in anchors.items():
        ids[indices] = anchor
    return ids


def retrieve_candidates(model, features, bank, args):
    with torch.inference_mode():
        outputs = [model.predict_embeddings(batch) for batch in features.split(args.batch_size)]
        baseline = torch.cat([row["position"] for row in outputs]).double()
        predicted_heading = F.normalize(torch.cat([row["heading"] for row in outputs]), dim=1)
    return baseline, predicted_heading, *visual_candidates(features, model.hidden_size, bank, args.candidates)


def error_summary(values):
    return {
        "count": len(values), "mean": fmean(values), "p50": median(values),
        "p90": quantiles(values, n=10, method="inclusive")[8] if len(values) > 1 else values[0],
    }


def summarize(name, split, samples, positions, frame, support, pairs):
    predictions = [frame.decode(position) for position in positions.tolist()]
    rows = []
    errors_by_group = defaultdict(list)
    for sample, prediction in zip(samples, predictions):
        error = distance_m(prediction, sample.gps)
        count = support[cell(frame.encode(sample.gps), 20 / frame.scale_m)]
        group = "unseen" if count == 0 else "sparse" if count <= 30 else "denser"
        errors_by_group[group].append(error)
        errors_by_group["all"].append(error)
        rows.append({
            "image": sample.name, "predicted_latitude": prediction[0], "predicted_longitude": prediction[1],
            "latitude": sample.gps[0], "longitude": sample.gps[1], "error_m": error,
        })
    metrics = [
        {"variant": name, "split": split, "metric": "gps_error_m", "group": group, **error_summary(errors)}
        for group, errors in errors_by_group.items()
    ]
    if pairs:
        gaps = [distance_m(predictions[i], predictions[j]) for i, j in pairs]
        metrics.append({
            "variant": name, "split": split, "metric": "opposite_view_gap_m", "group": "all",
            **error_summary(gaps),
        })
    return rows, metrics


def evaluate(split, model, samples, features, frame, bank, args, support):
    baseline, predicted_heading, similarity, visual_top, candidates, candidate_locations = retrieve_candidates(
        model, features, bank, args,
    )
    visual_center, weights = weighted_position(visual_top, candidate_locations, args.temperature)
    spread = candidate_spread_m(candidate_locations, visual_center, weights, frame.scale_m)
    blend = (0.5 * visual_confidence(visual_top[:, 0]) * (1 - spread / args.spread_m).clamp(0, 1)).unsqueeze(1)
    variants = {
        "incumbent": baseline,
        "visual-retrieval": visual_center,
        "visual-blend": baseline.lerp(visual_center, blend),
    }
    heading_modes = {"predicted": predicted_heading}
    if split == "validation":
        heading_modes["oracle"] = torch.tensor([sample.heading for sample in samples], dtype=features.dtype)
    for mode, query_headings in heading_modes.items():
        for strength in args.heading_weights:
            conditioned = heading_scores(similarity, query_headings, bank, candidates, strength)
            location, _ = weighted_position(conditioned, candidate_locations, args.temperature)
            variants[f"{mode}-retrieval-{strength:g}"] = location
            variants[f"{mode}-blend-{strength:g}"] = baseline.lerp(location, blend)

    pairs = list(opposite_view_pairs(samples)) if split == "validation" else []
    summary = []
    for name, positions in variants.items():
        rows, metrics = summarize(name, split, samples, positions, frame, support, pairs)
        if name == "incumbent":
            with (args.checkpoint.parent / f"{split}_predictions.csv").open(encoding="utf-8", newline="") as file:
                saved = {
                    r["image"]: (float(r["predicted_latitude"]), float(r["predicted_longitude"]))
                    for r in csv.DictReader(file)
                }
            if len(saved) != len(rows) or any(distance_m(
                saved[row["image"]], (row["predicted_latitude"], row["predicted_longitude"]),
            ) > 0.05 for row in rows):
                raise ValueError(f"Cached incumbent predictions did not reproduce the saved {split} run")
        destination = args.output / name
        destination.mkdir(exist_ok=True)
        write_predictions(destination / f"{split}_predictions.csv", rows)
        summary.extend(metrics)
    return summary, {
        "queries": len(samples), "blended_queries": int((blend > 0).sum()),
        "mean_retrieval_weight": float(blend.mean()), "opposite_view_pairs": len(pairs),
    }


def add_retrieval_arguments(parser):
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed-session-holdout"))
    parser.add_argument("--feature-cache-dir", type=Path, default=Path("data/.dino-features"))
    parser.add_argument("--cache-device", default="mps", help="device used to build the cached features")
    parser.add_argument("--seed", type=int, default=5190, help="original split and augmentation seed")
    parser.add_argument("--workers", type=int, default=2, help="worker count used to build the cache")
    parser.add_argument("--batch-size", type=int, default=16, help="batch size used to build the cache")
    parser.add_argument("--anchor-width-m", type=float, default=10)
    parser.add_argument("--heading-bins", type=int, default=8)
    parser.add_argument("--candidates", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.035)
    parser.add_argument("--spread-m", type=float, default=40)


def load_retrieval_data(args):
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = reference_model(checkpoint)
    frame = GPSFrame(**checkpoint["gps_frame"])
    samples = read_manifest(args.data_dir / "train.csv", require_heading=True)
    training, validation = split_training(samples, 0.2, 5, args.seed)
    if [s.name for s in validation] != checkpoint["validation_images"]:
        raise ValueError("The validation fold does not match the checkpoint")
    test = read_manifest(args.data_dir / "test.csv", require_heading=False)
    train_features = cached_clean_views(model, training, frame, args, "training")
    return model, frame, training, validation, test, train_features


def load_retrieval_setup(args):
    model, frame, training, validation, test, train_features = load_retrieval_data(args)
    bank = build_prototypes(training, descriptor(train_features, model.hidden_size), frame,
                            args.anchor_width_m, args.heading_bins)
    print(f"Built {len(bank[2])} directional prototypes over {len(bank[1])} training anchors", flush=True)
    support = Counter(cell(frame.encode(sample.gps), 20 / frame.scale_m) for sample in training)
    return model, frame, validation, test, bank, support


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_retrieval_arguments(parser)
    parser.add_argument("--heading-weights", type=float, nargs="+", default=(0.02, 0.05, 0.1))
    args = parser.parse_args()
    scales = (args.anchor_width_m, args.temperature, args.spread_m, *args.heading_weights)
    if any(not math.isfinite(value) or value <= 0 for value in scales):
        parser.error("width, temperature, spread, and heading weights must be positive and finite")
    if min(args.heading_bins, args.candidates, args.batch_size) < 1 or args.workers < 0:
        parser.error("invalid heading bin, candidate, batch, or worker count")
    if len(set(args.heading_weights)) != len(args.heading_weights):
        parser.error("heading weights must be distinct")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("--output must be a new or empty directory")
    args.output.mkdir(parents=True, exist_ok=True)
    try:
        model, frame, validation, test, bank, support = load_retrieval_setup(args)
        diagnostics = {"anchors": len(bank[1]), "prototypes": len(bank[2]), "training_images": sum(support.values())}
        summary = []
        for split, images in (("validation", validation), ("test", test)):
            features = cached_clean_views(model, images, frame, args, split)
            rows, diagnostics[split] = evaluate(split, model, images, features, frame, bank, args, support)
            summary.extend(rows)
        with (args.output / "summary.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
        (args.output / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8")
        for row in summary:
            if row["metric"] == "gps_error_m" and row["group"] == "all":
                print(f"{row['split']} {row['variant']}: " +
                      " / ".join(f"{row[metric]:.2f}" for metric in ("mean", "p50", "p90")), flush=True)
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
