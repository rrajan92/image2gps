"""Sweep heading and zone supervision for the continuous soft-zone GPS head."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
import math
from pathlib import Path
import subprocess
import sys

from image2gps.metrics import format_gps_comparison, gps_summary_fields
from scripts.run_zone_experiment import summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed-session-holdout"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-run", type=Path, required=True, help="best prior soft-zone run")
    parser.add_argument("--validation-reference-run", type=Path, help="additional prior validation winner")
    parser.add_argument("--gps-reference-run", type=Path, required=True, help="continuous GPS-only baseline")
    parser.add_argument("--feature-cache-dir", type=Path, default=Path("data/.dino-features"))
    parser.add_argument("--heading-weights", nargs="+", type=float, default=(0, 0.05, 0.1, 0.25, 0.5, 1.0))
    parser.add_argument("--heading-gem", action="store_true", help="include GeM in the heading head")
    parser.add_argument("--zone-weights", nargs="+", type=float, default=(0, 0.1, 0.25, 0.5))
    parser.add_argument("--zone-size-m", type=float, default=40)
    parser.add_argument("--batch-grid-size-m", type=float, help="interleave training photos by location")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=5190)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--jobs", type=int, default=1, help="number of concurrent trainer processes")
    args = parser.parse_args()
    for name, weights in (("--heading-weights", args.heading_weights), ("--zone-weights", args.zone_weights)):
        if len(set(weights)) != len(weights) or any(not math.isfinite(w) or w < 0 for w in weights):
            parser.error(f"{name} requires distinct finite nonnegative values")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.heading_gem and 0 in args.heading_weights:
        parser.error("--heading-gem requires positive --heading-weights")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("--output must be a new or empty directory")
    logs = args.output / "logs"
    logs.mkdir(parents=True)
    combinations = list(product(args.heading_weights, args.zone_weights))
    common = [
        sys.executable, "-m", "image2gps.train", "--data-dir", str(args.data_dir),
        "--backbone", "dinov2-small", "--dino-pooling", "gem-strips",
        "--zone-size-m", str(args.zone_size_m), "--zone-mode", "soft",
        "--feature-cache-dir", str(args.feature_cache_dir), "--checkpoint-metric", "location_mean_m",
        "--device", args.device, "--workers", str(args.workers), "--seed", str(args.seed),
        "--epochs", str(args.epochs), "--batch-size", str(args.batch_size),
    ]
    if args.heading_gem:
        common.append("--heading-gem")
    if args.batch_grid_size_m is not None:
        common.extend(("--batch-grid-size-m", str(args.batch_grid_size_m)))

    def train(weights):
        heading, zone = weights
        name = f"heading-{heading}-zone-{zone}"
        output = args.output / name
        log = logs / f"{name}.log"
        with log.open("w", encoding="utf-8") as destination:
            result = subprocess.run([
                *common, "--heading-weight", str(heading), "--zone-loss-weight", str(zone),
                "--output", str(output),
            ], stdout=destination, stderr=subprocess.STDOUT)
        if result.returncode:
            raise ValueError(f"{name} exited with status {result.returncode}. See {log}")
        report = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
        print(f"{name}: {format_gps_comparison(gps_summary_fields(report))}", flush=True)
        return name, output

    try:
        with ThreadPoolExecutor(max_workers=args.jobs) as executor:
            runs = list(executor.map(train, combinations))
        references = [("leaderboard-best", args.reference_run), ("gps-only-reference", args.gps_reference_run)]
        if args.validation_reference_run is not None:
            references.insert(1, ("previous-validation-best", args.validation_reference_run))
        rows = summarize(args.output, (), args.data_dir, args.seed, references + runs)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"error: {error}\n")
    best = min(rows[len(references):], key=lambda row: row["validation_gps_mean_m"])
    print(f"Best validation: {best['run']} at {best['validation_gps_mean_m']:.2f} m")


if __name__ == "__main__":
    main()
