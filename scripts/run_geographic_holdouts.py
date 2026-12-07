"""Compare sampling policies on buffered campus photo holdouts."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from itertools import product
import json
import math
from pathlib import Path
from statistics import fmean
import subprocess
import sys

from image2gps.data import GPSFrame, read_manifest, split_training
from image2gps.metrics import format_gps_comparison, gps_summary_fields


# Rectangles in local east/north meters relative to the original training origin.
CAMPUS_BLOCKS = {
    "southwest": (-80, 40, -160, -80),
    "central": (-40, 40, -40, 40),
    "northeast": (0, 160, 40, 120),
}


def create_folds(data_dir, output, buffer_m):
    source = data_dir / "train.csv"
    pool, session_validation = split_training(read_manifest(source, require_heading=True), 0.2, 5, 5190)
    frame = GPSFrame.fit(pool)
    positions = {sample.name: tuple(axis * frame.scale_m for axis in frame.encode(sample.gps)) for sample in pool}
    with source.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames
        records = {row["image"]: row for row in reader}

    folds = {}
    audit = {
        "origin": [frame.latitude, frame.longitude], "buffer_m": buffer_m,
        "excluded_original_session_validation": len(session_validation), "folds": {},
    }
    for name, (west, east, south, north) in CAMPUS_BLOCKS.items():
        def block_distance(point):
            x, y = point
            return math.hypot(max(west - x, x - east, 0), max(south - y, y - north, 0))

        validation_attempts = {
            sample.recording for sample in pool
            if not sample.is_video_frame and not sample.train_only and block_distance(positions[sample.name]) == 0
        }
        validation = [sample for sample in pool if not sample.is_video_frame and sample.recording in validation_attempts]
        val_points = {positions[sample.name] for sample in validation}
        if not val_points:
            raise ValueError(f"{name} has no eligible photos")

        near = {
            sample.name for sample in pool
            if block_distance(positions[sample.name]) <= buffer_m
            or any(math.dist(positions[sample.name], point) <= buffer_m for point in val_points)
        }
        blocked_attempts = {
            sample.recording for sample in pool if not sample.is_video_frame and sample.name in near
        } | validation_attempts
        training = [
            sample for sample in pool
            if sample.name not in near and (sample.is_video_frame or sample.recording not in blocked_attempts)
        ]
        if not training:
            raise ValueError(f"{name} leaves no training images")

        path = output / f"{name}.csv"
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(dict(records[sample.name], split=split) for split, images in
                             (("train", training), ("validation", validation)) for sample in images)
        folds[name] = path
        audit["folds"][name] = {
            "bounds_m": [west, east, south, north], "validation_images": len(validation),
            "validation_attempts": len(validation_attempts), "training_images": len(training),
            "buffered_outside_validation": len(pool) - len(training) - len(validation),
            "training_video_frames": sum(sample.is_video_frame for sample in training),
            "nearest_training_image_m": min(math.dist(positions[sample.name], point)
                                            for sample in training for point in val_points),
        }
        print(f"{name}: {len(training)} training images, {len(validation)} held-out photos", flush=True)
    (output / "folds.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return folds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed-session-holdout"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--leaderboard-run", type=Path)
    parser.add_argument("--interleaved-run", type=Path)
    parser.add_argument("--balanced-against", type=Path, help="add square-root sampling against a completed holdout sweep")
    parser.add_argument("--feature-cache-dir", type=Path, default=Path("data/.dino-features"))
    parser.add_argument("--buffer-m", type=float, default=10)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.jobs < 1 or not math.isfinite(args.buffer_m) or args.buffer_m < 0:
        parser.error("jobs must be positive and the buffer must be finite and nonnegative")
    if args.balanced_against is None and (args.leaderboard_run is None or args.interleaved_run is None):
        parser.error("provide --leaderboard-run and --interleaved-run for a new holdout sweep")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("--output must be a new or empty directory")
    logs = args.output / "logs"
    logs.mkdir(parents=True)
    if args.balanced_against is None:
        folds = create_folds(args.data_dir, args.output, args.buffer_m)
        configurations = product(folds, ("shuffle", "interleaved"))
        references = [
            ("session", "shuffle", args.leaderboard_run),
            ("session", "interleaved", args.interleaved_run),
        ]
    else:
        with (args.balanced_against / "summary.csv").open(encoding="utf-8", newline="") as file:
            references = [
                (row["fold"], row["sampling"], Path(row["checkpoint"]).parent)
                for row in csv.DictReader(file) if row["sampling"] in ("shuffle", "interleaved")
            ]
        folds = {fold: args.balanced_against / f"{fold}.csv" for fold in CAMPUS_BLOCKS}
        configurations = product(("session", *folds), ("sqrt-balanced",))
    base = [
        sys.executable, "-m", "image2gps.train", "--data-dir", str(args.data_dir),
        "--backbone", "dinov2-small", "--dino-pooling", "gem-strips",
        "--zone-size-m", "40", "--zone-mode", "soft", "--zone-loss-weight", "0.25",
        "--heading-weight", "0.05", "--feature-cache-dir", str(args.feature_cache_dir),
        "--seed", "5190", "--device", args.device, "--workers", str(args.workers),
        "--epochs", "20", "--batch-size", "16", "--checkpoint-metric", "location_mean_m",
    ]

    def train(config):
        fold, sampling = config
        name = f"{fold}-{sampling}"
        folder = args.output / name
        command = [*base, "--output", str(folder)]
        if fold != "session":
            command.extend(("--train-manifest", str(folds[fold]), "--reuse-training-cache"))
        if sampling in ("interleaved", "sqrt-balanced"):
            command.extend(("--batch-grid-size-m", "20"))
        if sampling == "sqrt-balanced":
            command.append("--balance-location-cells")
        log = logs / f"{name}.log"
        with log.open("w", encoding="utf-8") as file:
            result = subprocess.run(command, stdout=file, stderr=subprocess.STDOUT)
        if result.returncode:
            raise ValueError(f"{name} exited with status {result.returncode}. See {log}")
        print(f"Completed {name}", flush=True)
        return fold, sampling, folder

    try:
        with ThreadPoolExecutor(max_workers=args.jobs) as executor:
            runs = list(executor.map(train, configurations))
        comparisons = [*references, *runs]
        rows = []
        for fold, sampling, folder in comparisons:
            report = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
            row = {
                "fold": fold, "sampling": sampling, "best_epoch": report["best_epoch"],
                **gps_summary_fields(report),
                "epoch_20_val_mean_m": report["history"][-1]["validation"]["location_mean_m"],
                "epoch_20_val_p50_m": report["history"][-1]["validation"]["location_median_m"],
                "epoch_20_val_p90_m": report["history"][-1]["validation"]["location_p90_m"],
                "zone_coverage": report["validation"]["zone_coverage"],
                "checkpoint": str(folder / "checkpoint.pt"),
            }
            rows.append(row)
            print(f"{fold} {sampling}: {format_gps_comparison(row)}", flush=True)
        with (args.output / "summary.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        for sampling in dict.fromkeys(row["sampling"] for row in rows):
            geographic = [row for row in rows if row["sampling"] == sampling and row["fold"] != "session"]
            print(f"{sampling}: average geographic mean/P50/P90",
                  "/".join(f"{fmean(row[f'validation_gps_{metric}_m'] for row in geographic):.2f}"
                           for metric in ("mean", "p50", "p90")), flush=True)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
