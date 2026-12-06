"""Compare paired sampling and GPS consistency on opposite-facing photographs."""

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys

from image2gps.data import distance_m, read_manifest, split_training
from image2gps.pairs import opposite_view_pairs


def pair_separation(path, samples, pairs):
    with path.open(encoding="utf-8", newline="") as source:
        predicted = {
            row["image"]: (float(row["predicted_latitude"]), float(row["predicted_longitude"]))
            for row in csv.DictReader(source)
        }
    distances = [distance_m(predicted[samples[a].name], predicted[samples[b].name]) for a, b in pairs]
    return statistics.fmean(distances), statistics.median(distances)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed-session-holdout"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--feature-cache-dir", type=Path, default=Path("data/.dino-features"))
    parser.add_argument("--pair-weight", type=float, default=0.25)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=5190)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if not math.isfinite(args.pair_weight) or args.pair_weight <= 0:
        parser.error("--pair-weight must be finite and positive for the consistency run")
    if args.batch_size < 2 or args.batch_size % 2:
        parser.error("--batch-size must be even and at least two")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("--output must be a new or empty directory")

    samples = read_manifest(args.data_dir / "train.csv", require_heading=True)
    train, validation = split_training(samples, 0.2, 5, args.seed)
    pairs = list(opposite_view_pairs(validation))
    if not pairs or not any(opposite_view_pairs(train)):
        parser.error("Both train and validation must have eligible opposite-facing photo pairs")

    command = [
        sys.executable, "-m", "image2gps.train", "--data-dir", str(args.data_dir),
        "--backbone", "dinov2-small", "--dino-pooling", "gem-strips",
        "--feature-cache-dir", str(args.feature_cache_dir), "--checkpoint-metric", "location_mean_m",
        "--heading-weight", "0", "--epochs", str(args.epochs), "--batch-size", str(args.batch_size),
        "--workers", str(args.workers), "--seed", str(args.seed), "--device", args.device,
    ]
    summary = []
    for name, options in (
        ("gps-only", []),
        ("paired-batches", ["--pair-batches"]),
        ("pair-consistency", ["--pair-batches", "--pair-weight", str(args.pair_weight)]),
    ):
        output = args.output / name
        print(f"Running {name}", flush=True)
        try:
            subprocess.run([*command, *options, "--output", str(output)], check=True)
        except subprocess.CalledProcessError as error:
            parser.exit(error.returncode, f"error: {name} trainer exited with status {error.returncode}\n")
        report = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
        pair_mean, pair_median = pair_separation(output / "validation_predictions.csv", validation, pairs)
        summary.append({
            "run": name,
            "pair_weight": report["pair_weight"],
            "best_epoch": report["best_epoch"],
            "validation_gps_mean_m": report["validation"]["location_mean_m"],
            "validation_pair_count": len(pairs),
            "validation_pair_separation_mean_m": pair_mean,
            "validation_pair_separation_median_m": pair_median,
            "test_gps_mean_m": report["test"]["location_mean_m"],
        })
    with (args.output / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    for row in summary:
        print(
            f"{row['run']}: validation GPS {row['validation_gps_mean_m']:.2f} m, "
            f"opposite-view gap {row['validation_pair_separation_mean_m']:.2f} m, "
            f"test GPS {row['test_gps_mean_m']:.2f} m",
            flush=True,
        )


if __name__ == "__main__":
    main()
