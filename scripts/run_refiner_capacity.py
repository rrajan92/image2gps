"""Compare GPS correction widths and depths on the fixed session split."""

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
from scripts.run_cell_weight_sweep import write_summary
from scripts.run_video_thinning import density_summary


WIDTHS = ((64,), (128,), (256,), (128, 128))
SEEDS = (5190, 5191, 5192)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed-session-holdout"))
    parser.add_argument("--feature-cache-dir", type=Path, default=Path("data/.dino-features"))
    parser.add_argument("--baseline-summary", type=Path, required=True, help="per-seed CSV from the cell-weight sweep")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("--output must be a new or empty directory")
    logs = args.output / "logs"
    logs.mkdir(parents=True)
    base = [
        sys.executable, "-m", "image2gps.train", "--data-dir", str(args.data_dir),
        "--backbone", "dinov2-small", "--dino-pooling", "gem-strips",
        "--zone-size-m", "40", "--zone-mode", "soft", "--zone-loss-weight", "0.25",
        "--heading-weight", "0.05", "--batch-grid-size-m", "20", "--location-balance-exponent", "0.5",
        "--feature-cache-dir", str(args.feature_cache_dir), "--seed", "5190",
        "--device", args.device, "--workers", str(args.workers),
        "--epochs", "20", "--batch-size", "16", "--checkpoint-metric", "location_mean_m",
    ]

    def train(config):
        widths, seed = config
        label = "x".join(str(width) for width in widths)
        name = f"refiner-{label}-seed-{seed}"
        if widths == (128,):
            folder = references[seed]
        else:
            folder = args.output / name
            command = [
                *base, "--output", str(folder), "--training-seed", str(seed),
                "--zone-refiner-widths", *(str(width) for width in widths),
            ]
            log = logs / f"{name}.log"
            with log.open("w", encoding="utf-8") as file:
                result = subprocess.run(command, stdout=file, stderr=subprocess.STDOUT)
            if result.returncode:
                raise ValueError(f"{name} exited with status {result.returncode}. See {log}")
        report = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        info = report["model"]
        if tuple(info.get("zone_refiner_widths", (128,))) != widths or report["training_seed"] != seed:
            raise ValueError(f"{folder} does not match the requested refiner and seed")
        history = report["history"]
        if len(history) != 20:
            raise ValueError(f"{folder} needs all 20 training epochs")
        row = {
            "run": name, "refiner_widths": label, "seed": seed, "best_epoch": report["best_epoch"],
            "trainable_parameters": info["trainable_parameters"], **gps_summary_fields(report),
            "epoch_20_train_loss": history[-1]["train"]["loss"],
            "epoch_20_validation_mean_m": history[-1]["validation"]["location_mean_m"],
            "checkpoint": str(folder / "checkpoint.pt"),
        }
        print(f"{name}: {format_gps_comparison(row)}", flush=True)
        return name, folder, row

    try:
        with args.baseline_summary.open(encoding="utf-8", newline="") as file:
            references = {
                int(row["seed"]): Path(row["checkpoint"]).parent for row in csv.DictReader(file)
                if row["fold"] == "session" and float(row["exponent"]) == 0.5
            }
        with ThreadPoolExecutor(max_workers=args.jobs) as executor:
            runs = list(executor.map(train, product(WIDTHS, SEEDS)))
        density = density_summary(args.data_dir, [(name, folder) for name, folder, _ in runs], args.output)
        by_density = {(row["run"], row["density"]): row for row in density}
        per_seed = []
        for name, _, row in runs:
            for label in ("sparse", "unseen", "denser"):
                group = by_density[name, label]
                row.update({f"{label}_{metric}_m": group[f"{metric}_m"] for metric in ("mean", "p50", "p90")})
            per_seed.append(row)
        averages = []
        for label in dict.fromkeys(row["refiner_widths"] for row in per_seed):
            group = [row for row in per_seed if row["refiner_widths"] == label]
            row = {"refiner_widths": label, "seeds": len(group), "trainable_parameters": group[0]["trainable_parameters"]}
            for field in group[0]:
                if field.endswith("_m") or field == "epoch_20_train_loss":
                    row[field] = fmean(seed_row[field] for seed_row in group)
            averages.append(row)
        write_summary(args.output / "per_seed.csv", per_seed)
        write_summary(args.output / "averages.csv", averages)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
