"""Compare fine-tuning depths on the same sessions and the deployed model's difficult photos."""

import argparse
from collections import defaultdict
from pathlib import Path

from image2gps.data import read_manifest, split_training
from scripts.run_heading_retrieval import error_summary
from scripts.run_retrieval_positions import read_predictions
from scripts.run_zone_query_ablation import save_csv


def read_candidate(folder, split, variant, samples):
    filename = f"{split}_{variant}.csv" if variant else f"{split}_predictions.csv"
    return read_predictions(folder / filename, samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed-session-holdout"))
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--run", action="append", nargs=3, metavar=("LABEL", "PREDICTION_DIR", "VARIANT"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=5190)
    args = parser.parse_args()
    _, validation = split_training(read_manifest(args.data_dir / "train.csv", require_heading=True), 0.2, 5, args.seed)
    test = read_manifest(args.data_dir / "test.csv", require_heading=False)
    rows = []
    for split, samples in (("validation", validation), ("test", test)):
        baseline = read_candidate(args.baseline, split, "", samples)
        errors = {"incumbent-26.8": [float(item["error_m"]) for item in baseline]}
        for label, folder, variant in args.run:
            predictions = read_candidate(Path(folder), split, variant, samples)
            errors[label] = [float(item["error_m"]) for item in predictions]
        groups = {"all": list(range(len(samples)))}
        if split == "validation":
            session_indices = defaultdict(list)
            for i, sample in enumerate(samples):
                session_indices[sample.recording.partition("/")[0]].append(i)
            groups.update(session_indices)
            groups["incumbent-worst-60"] = sorted(groups["all"], key=errors["incumbent-26.8"].__getitem__)[-60:]
        for group, indices in groups.items():
            old = error_summary([errors["incumbent-26.8"][i] for i in indices])
            for label, values in errors.items():
                stats = error_summary([values[i] for i in indices])
                rows.append({"variant": label, "split": split, "group": group, **stats,
                             "mean_delta_m": stats["mean"] - old["mean"]})
                if group == "all":
                    print(split, label, " / ".join(f"{stats[key]:.2f}" for key in ("mean", "p50", "p90")))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_csv(args.output, rows)


if __name__ == "__main__":
    main()
