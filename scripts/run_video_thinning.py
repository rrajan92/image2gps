"""Compare capped video views with full 20 m location-interleaved training."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from itertools import product
import math
from pathlib import Path
import statistics
import subprocess
import sys

from image2gps.data import GPSFrame, read_manifest, split_training
from image2gps.metrics import format_gps_comparison
from scripts.run_zone_experiment import summarize


SPLIT_SEED = 5190


def density_summary(data_dir, runs, output):
    train, _ = split_training(read_manifest(data_dir / "train.csv", require_heading=True), 0.2, 5, SPLIT_SEED)
    frame = GPSFrame.fit(train)
    width = 20 / frame.scale_m

    def cell(gps):
        return tuple(math.floor(axis / width) for axis in frame.encode(gps))

    support = Counter(cell(sample.gps) for sample in train)
    rows = []
    for name, folder in runs:
        groups = defaultdict(list)
        with (folder / "validation_predictions.csv").open(encoding="utf-8", newline="") as source:
            for row in csv.DictReader(source):
                location = float(row["latitude"]), float(row["longitude"])
                count = support[cell(location)]
                label = "unseen" if count == 0 else "sparse" if count <= 30 else "denser"
                groups[label].append(float(row["error_m"]))
        for label, values in groups.items():
            rows.append({
                "run": name, "density": label, "images": len(values),
                "mean_m": statistics.fmean(values), "p50_m": statistics.median(values),
                "p90_m": statistics.quantiles(values, n=10, method="inclusive")[8] if len(values) > 1 else values[0],
            })
    with (output / "validation_by_training_density.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed-session-holdout"))
    parser.add_argument("--feature-cache-dir", type=Path, default=Path("data/.dino-features"))
    parser.add_argument("--leaderboard-run", type=Path, required=True)
    parser.add_argument("--interleaved-reference-run", type=Path, required=True, help="existing full run with seed 5190")
    parser.add_argument("--video-view-cap", type=int, default=10)
    parser.add_argument("--seeds", nargs="+", type=int, default=(5190, 5191, 5192))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.video_view_cap < 1 or args.jobs < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("provide a positive cap and job count and distinct seeds")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("--output must be a new or empty directory")
    logs = args.output / "logs"
    logs.mkdir(parents=True)
    base = [
        sys.executable, "-m", "image2gps.train", "--data-dir", str(args.data_dir),
        "--backbone", "dinov2-small", "--dino-pooling", "gem-strips",
        "--zone-size-m", "40", "--zone-mode", "soft", "--zone-loss-weight", "0.25",
        "--heading-weight", "0.05", "--batch-grid-size-m", "20",
        "--feature-cache-dir", str(args.feature_cache_dir), "--seed", str(SPLIT_SEED),
        "--device", args.device, "--workers", str(args.workers),
        "--epochs", "20", "--batch-size", "16", "--checkpoint-metric", "location_mean_m",
    ]

    def train(config):
        seed, thinned = config
        name = f"{'thinned' if thinned else 'full'}-{seed}"
        if not thinned and seed == SPLIT_SEED:
            return name, args.interleaved_reference_run
        folder = args.output / name
        command = [*base, "--training-seed", str(seed), "--output", str(folder)]
        if thinned:
            command.extend(("--video-view-cap", str(args.video_view_cap)))
        log = logs / f"{name}.log"
        with log.open("w", encoding="utf-8") as file:
            result = subprocess.run(command, stdout=file, stderr=subprocess.STDOUT)
        if result.returncode:
            raise ValueError(f"{name} exited with status {result.returncode}. See {log}")
        print(f"Completed {name}", flush=True)
        return name, folder

    try:
        with ThreadPoolExecutor(max_workers=args.jobs) as executor:
            runs = list(executor.map(train, product(args.seeds, (False, True))))
        comparisons = [("leaderboard-best", args.leaderboard_run), *runs]
        rows = summarize(args.output, (), args.data_dir, SPLIT_SEED, comparisons)
        density_summary(args.data_dir, comparisons, args.output)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"error: {error}\n")
    for row in rows:
        print(f"{row['run']}: {format_gps_comparison(row)}", flush=True)


if __name__ == "__main__":
    main()
