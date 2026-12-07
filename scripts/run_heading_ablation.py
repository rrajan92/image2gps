"""Compare heading loss weights with the same frozen DINOv2 features."""

import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed-session-holdout"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--feature-cache-dir", type=Path, default=Path("data/.dino-features"))
    parser.add_argument("--dino-pooling", default="gem-strips")
    parser.add_argument("--shared-residual", action="store_true")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=5190)
    parser.add_argument("--device", default="auto")
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--heading-weight", type=float, default=1.0,
                         help="multitask weight in the default GPS-only comparison")
    weights.add_argument("--heading-weights", type=float, nargs="+",
                         help="run a sweep of distinct nonnegative heading weights")
    args = parser.parse_args()
    if args.heading_weights is not None:
        if any(not math.isfinite(weight) or weight < 0 for weight in args.heading_weights):
            parser.error("--heading-weights must be finite and nonnegative")
        if len(set(args.heading_weights)) != len(args.heading_weights):
            parser.error("--heading-weights must be distinct")
        runs = [(f"heading-{weight}", weight) for weight in args.heading_weights]
    elif not math.isfinite(args.heading_weight) or args.heading_weight <= 0:
        parser.error("--heading-weight must be finite and positive for the multitask run")
    else:
        runs = [("gps-only", 0.0), ("gps-plus-heading", args.heading_weight)]
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("--output must be a new or empty directory")

    command = [
        sys.executable, "-m", "image2gps.train",
        "--data-dir", str(args.data_dir),
        "--backbone", "dinov2-small", "--dino-pooling", args.dino_pooling,
        "--feature-cache-dir", str(args.feature_cache_dir),
        "--checkpoint-metric", "location_mean_m",
        "--epochs", str(args.epochs), "--batch-size", str(args.batch_size),
        "--workers", str(args.workers), "--seed", str(args.seed), "--device", args.device,
    ]
    if args.shared_residual:
        command.append("--shared-residual")
    summary = []
    for name, weight in runs:
        output = args.output / name
        print(f"Training {name} with heading loss weight {weight:g}", flush=True)
        try:
            subprocess.run([*command, "--heading-weight", str(weight), "--output", str(output)], check=True)
        except subprocess.CalledProcessError as error:
            parser.exit(error.returncode, f"error: {name} trainer exited with status {error.returncode}\n")
        report = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
        summary.append({
            "run": name,
            "heading_weight": weight,
            "best_epoch": report["best_epoch"],
            "validation_gps_mean_m": report["validation"]["location_mean_m"],
            "validation_gps_p50_m": report["validation"]["location_median_m"],
            "validation_gps_p90_m": report["validation"]["location_p90_m"],
            "validation_heading_mae_deg": report["validation"].get("heading_mae_deg"),
            "test_gps_mean_m": report["test"]["location_mean_m"],
            "test_gps_p50_m": report["test"]["location_median_m"],
            "test_gps_p90_m": report["test"]["location_p90_m"],
        })

    with (args.output / "summary.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print("\nHeading weight    Validation mean/P50/P90 (m)    Local test mean/P50/P90 (m)")
    for row in summary:
        validation = " / ".join(f"{row[f'validation_gps_{metric}_m']:.2f}" for metric in ("mean", "p50", "p90"))
        test = " / ".join(f"{row[f'test_gps_{metric}_m']:.2f}" for metric in ("mean", "p50", "p90"))
        print(f"{row['heading_weight']:14g}    {validation:28}    {test}")


if __name__ == "__main__":
    main()
