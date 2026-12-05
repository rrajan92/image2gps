"""Make a fixed validation split with one A and one B photo session."""

import argparse
from collections import Counter
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from prepare_dataset import copy_manifest_images, read_csv, write_csv


def export_split(source, output, validation_a, validation_b):
    if not validation_a.endswith("_A") or not validation_b.endswith("_B"):
        raise ValueError("Select one session ending in _A and one ending in _B")
    if output.exists():
        raise ValueError(f"Output already exists: {output}. Choose a new --output directory.")

    rows = read_csv(source / "train.csv")
    validation_sessions = {validation_a, validation_b}
    validation_counts = Counter()
    usable_counts = Counter()
    for row in rows:
        is_photo = row["timestamp_source"] == "measurements.csv"
        session = row["recording"].partition("/")[0]
        row["split"] = "validation" if is_photo and session in validation_sessions else "train"
        if not is_photo:
            row["train_only"] = "true"
        if row["split"] == "validation" and (row.get("train_only") or "").strip().lower() == "true":
            raise ValueError(f"Validation session {session} contains train-only photos")
        if (row.get("is_valid") or "").strip().lower() != "false":
            usable_counts[row["split"]] += 1
            if row["split"] == "validation":
                validation_counts[session] += 1
    if missing := validation_sessions.difference(validation_counts):
        raise ValueError(f"No usable photos for validation session(s): {', '.join(sorted(missing))}")
    if not usable_counts["train"]:
        raise ValueError("The selected sessions leave no usable training rows")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".image2gps-", dir=output.parent) as temp:
        staged = Path(temp) / "dataset"
        staged.mkdir()
        copy_manifest_images(source, staged, rows, "train")
        copy_manifest_images(source, staged, read_csv(source / "test.csv"), "test")
        for name in ("test.csv", "exclusions.csv", "filter_summary.json"):
            if name == "test.csv" or (source / name).is_file():
                shutil.copyfile(source / name, staged / name)
        fields = tuple(dict.fromkeys((*rows[0], "train_only")))
        write_csv(staged / "train.csv", fields, rows)
        staged.rename(output)

    for session, count in sorted(validation_counts.items()):
        print(f"Validation session {session}: {count} usable photos")
    print(f"{usable_counts['train']} usable training images, {usable_counts['validation']} validation images")
    print(f"Dataset written to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-a", required=True)
    parser.add_argument("--validation-b", required=True)
    args = parser.parse_args()
    try:
        export_split(args.input, args.output.resolve(), args.validation_a, args.validation_b)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
