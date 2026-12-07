"""Compare GPS correction with and without predicted yaw."""

import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import sys

from image2gps.data import read_manifest, split_training
from image2gps.metrics import format_gps_comparison, gps_summary_fields
from image2gps.model import DINO_GPS_CORRECTIONS
from image2gps.pairs import opposite_view_pairs
from scripts.run_opposite_view_experiment import pair_separation


def summarize_run(name, output, validation, pairs):
    report = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    mean_gap, median_gap = pair_separation(output / "validation_predictions.csv", validation, pairs)
    return {
        "run": name,
        "heading_weight": report["heading_weight"],
        "heading_gem": report["model"].get("heading_gem", False),
        "batch_grid_size_m": report.get("batch_grid_size_m"),
        "best_epoch": report["best_epoch"],
        **gps_summary_fields(report),
        "validation_heading_mae_deg": report["validation"].get("heading_mae_deg"),
        "validation_pair_count": len(pairs),
        "validation_pair_separation_mean_m": mean_gap,
        "validation_pair_separation_median_m": median_gap,
        "checkpoint": str(output / "checkpoint.pt"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed-session-holdout"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--feature-cache-dir", type=Path, default=Path("data/.dino-features"))
    parser.add_argument("--heading-weight", type=float, default=0.05)
    parser.add_argument("--corrections", nargs="+", choices=DINO_GPS_CORRECTIONS,
                        default=("strips", "strips-yaw"))
    parser.add_argument("--reference-run", type=Path, help="include the best prior checkpoint in the comparison")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=5190)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if not math.isfinite(args.heading_weight) or args.heading_weight <= 0:
        parser.error("--heading-weight must be finite and positive")
    if len(set(args.corrections)) != len(args.corrections):
        parser.error("--corrections must be distinct")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("--output must be a new or empty directory")

    samples = read_manifest(args.data_dir / "train.csv", require_heading=True)
    _, validation = split_training(samples, 0.2, 5, args.seed)
    pairs = list(opposite_view_pairs(validation))
    if not pairs:
        parser.error("Validation must contain eligible opposite-facing photo pairs")

    command = [
        sys.executable, "-m", "image2gps.train", "--data-dir", str(args.data_dir),
        "--backbone", "dinov2-small", "--dino-pooling", "gem-strips",
        "--feature-cache-dir", str(args.feature_cache_dir), "--checkpoint-metric", "location_mean_m",
        "--heading-weight", str(args.heading_weight), "--epochs", str(args.epochs), "--batch-size", str(args.batch_size),
        "--workers", str(args.workers), "--seed", str(args.seed), "--device", args.device,
    ]
    summary = []
    if args.reference_run is not None:
        test = read_manifest(args.data_dir / "test.csv", require_heading=False)
        for split, samples in (("validation", validation), ("test", test)):
            with (args.reference_run / f"{split}_predictions.csv").open(encoding="utf-8", newline="") as file:
                reference_labels = {
                    row["image"]: (float(row["latitude"]), float(row["longitude"]))
                    for row in csv.DictReader(file)
                }
            if reference_labels != {sample.name: sample.gps for sample in samples}:
                parser.error(f"The reference run must use the same {split} images and GPS labels")
        summary.append(summarize_run("best-prior", args.reference_run, validation, pairs))
    for name in args.corrections:
        output = args.output / name
        print(f"Running {name} GPS correction", flush=True)
        try:
            subprocess.run([*command, "--gps-correction", name, "--output", str(output)], check=True)
        except subprocess.CalledProcessError as error:
            parser.exit(error.returncode, f"error: {name} trainer exited with status {error.returncode}\n")
        summary.append(summarize_run(name, output, validation, pairs))

    with (args.output / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    for row in summary:
        print(
            f"{row['run']}: {format_gps_comparison(row)} | "
            f"opposite-view gap {row['validation_pair_separation_mean_m']:.2f} m",
            flush=True,
        )


if __name__ == "__main__":
    main()
