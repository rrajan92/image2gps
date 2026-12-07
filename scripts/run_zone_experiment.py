"""Train and compare coarse-to-fine GPS heads at several grid sizes."""

import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import sys

from image2gps.data import read_manifest, split_training
from image2gps.metrics import format_gps_comparison
from image2gps.pairs import opposite_view_pairs
from scripts.run_yaw_conditioning import summarize_run


def summarize(output, sizes, data_dir, seed, references):
    samples = read_manifest(data_dir / "train.csv", require_heading=True)
    _, validation = split_training(samples, 0.2, 5, seed)
    test = read_manifest(data_dir / "test.csv", require_heading=False)
    pairs = list(opposite_view_pairs(validation))
    if not pairs:
        raise ValueError("Comparison requires opposite-facing validation pairs")
    runs = dict(references)
    runs.update((f"zone-{size:g}m", output / f"zone-{size:g}m") for size in sizes)
    summary = []
    for name, folder in runs.items():
        for split, samples in (("validation", validation), ("test", test)):
            with (folder / f"{split}_predictions.csv").open(encoding="utf-8", newline="") as file:
                labels = {
                    row["image"]: (float(row["latitude"]), float(row["longitude"]))
                    for row in csv.DictReader(file)
                }
            if labels != {sample.name: sample.gps for sample in samples}:
                raise ValueError(f"{name} must have the same {split} images and labels")
        report = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        row = summarize_run(name, folder, validation, pairs)
        if grid := report["model"].get("zone_grid"):
            row.update(
                zone_size_m=grid["size_m"], training_zones=len(grid["cells"]),
                zone_mode=grid.get("mode", "hard"),
                zone_loss_weight=report["zone_loss_weight"],
                validation_zone_coverage=report["validation"]["zone_coverage"],
                validation_zone_accuracy=report["validation"]["zone_accuracy"],
            )
        summary.append(row)
    with (output / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        fields = list(dict.fromkeys(key for row in summary for key in row))
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed-session-holdout"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--feature-cache-dir", type=Path, default=Path("data/.dino-features"))
    parser.add_argument("--zone-sizes", nargs="+", type=float, default=(25, 30, 40))
    parser.add_argument("--zone-mode", choices=("hard", "soft"), default="hard")
    parser.add_argument("--zone-loss-weight", type=float, default=0.25)
    parser.add_argument("--heading-weight", type=float, default=0.05)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=5190)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--reference-run", type=Path, required=True)
    parser.add_argument("--heading-reference-run", type=Path, required=True)
    parser.add_argument("--hard-zone-reference-run", type=Path)
    args = parser.parse_args()
    if len(set(args.zone_sizes)) != len(args.zone_sizes) or any(
        not math.isfinite(size) or size <= 0 for size in args.zone_sizes
    ):
        parser.error("--zone-sizes must be distinct finite positive values")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("--output must be a new or empty directory")
    try:
        reference = json.loads((args.heading_reference_run / "metrics.json").read_text(encoding="utf-8"))
        if reference["heading_weight"] != args.heading_weight:
            raise ValueError("The heading reference must use the same --heading-weight")
        for size in args.zone_sizes:
            subprocess.run([
                sys.executable, "-m", "image2gps.train", "--data-dir", str(args.data_dir),
                "--backbone", "dinov2-small", "--dino-pooling", "gem-strips",
                "--heading-weight", str(args.heading_weight), "--zone-size-m", str(size),
                "--zone-mode", args.zone_mode,
                "--zone-loss-weight", str(args.zone_loss_weight), "--checkpoint-metric", "location_mean_m",
                "--feature-cache-dir", str(args.feature_cache_dir), "--device", args.device,
                "--workers", str(args.workers), "--epochs", str(args.epochs),
                "--batch-size", str(args.batch_size), "--seed", str(args.seed),
                "--output", str(args.output / f"zone-{size:g}m"),
            ], check=True)
        references = [("best-prior", args.reference_run), ("continuous-with-heading", args.heading_reference_run)]
        if args.hard_zone_reference_run is not None:
            references.append(("hard-zone-reference", args.hard_zone_reference_run))
        rows = summarize(args.output, args.zone_sizes, args.data_dir, args.seed, references)
    except subprocess.CalledProcessError as error:
        parser.exit(error.returncode, f"error: trainer exited with status {error.returncode}\n")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"error: {error}\n")
    for row in rows:
        print(f"{row['run']}: {format_gps_comparison(row)}")


if __name__ == "__main__":
    main()
