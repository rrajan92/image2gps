"""Sweep cell-weight exponents, then test the best alternative on geographic folds."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from itertools import product
import json
from pathlib import Path
from statistics import fmean
import subprocess
import sys

from image2gps.metrics import format_gps_comparison, gps_summary_fields
from scripts.run_geographic_holdouts import CAMPUS_BLOCKS
from scripts.run_video_thinning import density_summary


REFERENCE_EXPONENT = 0.5
SPLIT_SEED = 5190
METRICS = ("mean", "p50", "p90")


def write_summary(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def result_row(fold, exponent, seed, folder):
    report = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    actual = report.get("location_balance_exponent", REFERENCE_EXPONENT if report.get("balance_location_cells") else None)
    if actual != exponent or report["training_seed"] != seed or report.get("video_view_cap") is not None:
        raise ValueError(f"{folder} does not match the requested exponent, seed, and uncapped sampling")
    final = report["history"][-1]["validation"]
    return {
        "fold": fold, "exponent": exponent, "seed": seed, "best_epoch": report["best_epoch"],
        **gps_summary_fields(report),
        "epoch_20_val_mean_m": final["location_mean_m"],
        "epoch_20_val_p50_m": final["location_median_m"],
        "epoch_20_val_p90_m": final["location_p90_m"],
        "checkpoint": str(folder / "checkpoint.pt"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed-session-holdout"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fold-dir", type=Path, required=True, help="existing buffered geographic manifests")
    parser.add_argument("--square-root-run-dir", type=Path, required=True, help="existing session and geographic 0.5 runs")
    parser.add_argument("--feature-cache-dir", type=Path, default=Path("data/.dino-features"))
    parser.add_argument("--exponents", nargs="+", type=float, default=(0.75, 0.5, 0.25, 0.0))
    parser.add_argument("--seeds", nargs="+", type=int, default=(5190, 5191, 5192))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.jobs < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("provide a positive job count and distinct seeds")
    if (REFERENCE_EXPONENT not in args.exponents or len(args.exponents) < 2
            or len(set(args.exponents)) != len(args.exponents) or any(not 0 <= x <= 1 for x in args.exponents)):
        parser.error("provide distinct exponents between 0 and 1, including 0.5 and an alternative")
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
        fold, exponent, seed = config
        name = f"{fold}-power-{exponent:g}-seed-{seed}"
        if exponent == REFERENCE_EXPONENT and seed == SPLIT_SEED:
            folder = args.square_root_run_dir / f"{fold}-sqrt-balanced"
        else:
            folder = args.output / name
            command = [
                *base, "--output", str(folder), "--training-seed", str(seed),
                "--location-balance-exponent", str(exponent),
            ]
            if fold != "session":
                command.extend(("--train-manifest", str(args.fold_dir / f"{fold}.csv"), "--reuse-training-cache"))
            log = logs / f"{name}.log"
            with log.open("w", encoding="utf-8") as file:
                result = subprocess.run(command, stdout=file, stderr=subprocess.STDOUT)
            if result.returncode:
                raise ValueError(f"{name} exited with status {result.returncode}. See {log}")
        row = result_row(fold, exponent, seed, folder)
        print(f"{name}: {format_gps_comparison(row)}", flush=True)
        return name, folder, row

    try:
        with ThreadPoolExecutor(max_workers=args.jobs) as executor:
            session = list(executor.map(train, product(("session",), args.exponents, args.seeds)))
            density = density_summary(args.data_dir, [(name, folder) for name, folder, _ in session], args.output)
            by_density = {(row["run"], row["density"]): row for row in density}
            per_seed = []
            for name, _, run in session:
                row = {**run, "run": name}
                for label in ("sparse", "unseen", "denser"):
                    group = by_density[name, label]
                    row.update({f"{label}_{metric}_m": group[f"{metric}_m"] for metric in METRICS})
                per_seed.append(row)
            averages = []
            for exponent in args.exponents:
                group = [row for row in per_seed if row["exponent"] == exponent]
                aggregate = {"exponent": exponent, "seeds": len(group)}
                for prefix in ("validation_gps", "test_gps", "sparse", "unseen", "denser"):
                    for metric in METRICS:
                        key = f"{prefix}_{metric}_m"
                        aggregate[key] = fmean(row[key] for row in group)
                averages.append(aggregate)
            write_summary(args.output / "session_per_seed.csv", per_seed)
            write_summary(args.output / "session_averages.csv", averages)
            alternative = min((row for row in averages if row["exponent"] != REFERENCE_EXPONENT),
                              key=lambda row: row["sparse_p90_m"])
            exponent = alternative["exponent"]
            print(f"Checking exponent {exponent:g} on geographic folds, selected by mean sparse P90", flush=True)
            geographic = list(executor.map(train, product(CAMPUS_BLOCKS, (REFERENCE_EXPONENT, exponent), (SPLIT_SEED,))))
            write_summary(args.output / "geographic_comparison.csv", [row for _, _, row in geographic])
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
