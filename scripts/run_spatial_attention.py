"""Compare matched visual and heading-conditioned spatial GPS heads."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from itertools import product
import json
from pathlib import Path
from statistics import fmean
import subprocess
import sys

from image2gps.data import read_manifest, split_training
from image2gps.metrics import format_gps_comparison, gps_summary_fields
from image2gps.pairs import opposite_view_pairs
from scripts.run_cell_weight_sweep import write_summary
from scripts.run_opposite_view_experiment import pair_separation
from scripts.run_video_thinning import density_summary


SEEDS = (5190, 5191, 5192)
ATTENTION_MODES = ("visual", "heading")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed-session-holdout"))
    parser.add_argument("--feature-cache-dir", type=Path, default=Path("data/.dino-features"))
    parser.add_argument("--baseline-summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--from-scratch", action="store_true",
                        help="train fresh heads for 20 epochs instead of continuing from the saved checkpoints")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    logs = args.output / "logs"
    if args.output.exists():
        parser.error("--output must be a new directory")
    logs.mkdir(parents=True)
    epochs, lr = ("20", "0.001") if args.from_scratch else ("10", "0.0003")
    common = [
        sys.executable, "-m", "image2gps.train", "--data-dir", str(args.data_dir),
        "--backbone", "dinov2-small", "--dino-pooling", "gem-strips", "--zone-mode", "soft",
        "--zone-size-m", "40", "--zone-loss-weight", "0.25", "--heading-weight", "0.05",
        "--batch-grid-size-m", "20", "--location-balance-exponent", "0.5",
        "--feature-cache-dir", str(args.feature_cache_dir), "--seed", "5190",
        "--epochs", epochs, "--lr", lr, "--batch-size", "16", "--checkpoint-metric", "location_mean_m",
        "--workers", str(args.workers), "--device", args.device,
    ]
    with args.baseline_summary.open(encoding="utf-8", newline="") as file:
        references = {
            int(row["seed"]): Path(row["checkpoint"]) for row in csv.DictReader(file)
            if row["fold"] == "session" and float(row["exponent"]) == 0.5
        }

    def train(config):
        mode, seed = config
        name = f"{mode}-{seed}"
        folder = args.output / name
        log = logs / f"{name}.log"
        command = [
            *common, "--output", str(folder), "--training-seed", str(seed),
            "--spatial-attention", "none" if mode == "continued" else mode,
        ]
        if not args.from_scratch:
            command.extend(("--warm-start", str(references[seed])))
        with log.open("w", encoding="utf-8") as file:
            result = subprocess.run(command, stdout=file, stderr=subprocess.STDOUT)
        if result.returncode:
            raise ValueError(f"{name} exited with status {result.returncode}. See {log}")
        return mode, seed, name, folder

    try:
        # One run populates the extra patch features before the other heads read them.
        first = ("visual", SEEDS[0])
        with ThreadPoolExecutor(max_workers=args.jobs) as executor:
            runs = [executor.submit(train, first)]
            if not args.from_scratch:
                runs.extend(executor.submit(train, ("continued", seed)) for seed in SEEDS)
            runs[0].result()
            runs.extend(executor.submit(train, config) for config in product(ATTENTION_MODES, SEEDS) if config != first)
            finished = [run.result() for run in runs]
        finished.extend(("incumbent", seed, f"incumbent-{seed}", references[seed].parent) for seed in SEEDS)
        density = density_summary(args.data_dir, [(name, folder) for _, _, name, folder in finished], args.output)
        sparse = {row["run"]: row for row in density if row["density"] == "sparse"}
        _, validation = split_training(read_manifest(args.data_dir / "train.csv", require_heading=True), 0.2, 5, 5190)
        pairs = list(opposite_view_pairs(validation))
        rows = []
        for mode, seed, name, folder in finished:
            report = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
            mean_gap, median_gap = pair_separation(folder / "validation_predictions.csv", validation, pairs)
            row = {
                "mode": mode, "seed": seed, "best_epoch": report["best_epoch"],
                "trainable_parameters": report["model"]["trainable_parameters"], **gps_summary_fields(report),
                **{f"sparse_{key}_m": sparse[name][f"{key}_m"] for key in ("mean", "p50", "p90")},
                "pair_gap_mean_m": mean_gap, "pair_gap_p50_m": median_gap,
                "heading_mae_deg": report["validation"]["heading_mae_deg"],
                "checkpoint": str(folder / "checkpoint.pt"),
            }
            rows.append(row)
            print(f"{name}: {format_gps_comparison(row)}", flush=True)
        write_summary(args.output / "per_seed.csv", rows)
        averages = []
        modes = ("incumbent", *ATTENTION_MODES) if args.from_scratch else ("incumbent", "continued", *ATTENTION_MODES)
        for mode in modes:
            group = [row for row in rows if row["mode"] == mode]
            average = {"mode": mode, "seeds": len(group), "trainable_parameters": group[0]["trainable_parameters"]}
            for key in group[0]:
                if key.endswith(("_m", "_deg")):
                    average[key] = fmean(row[key] for row in group)
            averages.append(average)
        write_summary(args.output / "averages.csv", averages)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
