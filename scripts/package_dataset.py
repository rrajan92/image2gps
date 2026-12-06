"""Package a fixed dataset split as portable ZIPs and assemble them after extraction."""

import argparse
import csv
from io import StringIO
from pathlib import Path, PurePosixPath, PureWindowsPath
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        return reader.fieldnames, list(reader)


def csv_text(fields, rows):
    output = StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue()


def image_paths(root, rows, directory):
    seen = set()
    for row in rows:
        name = row["image"]
        path = PurePosixPath(name)
        key = name.casefold()
        if (
            len(path.parts) < 2 or path.parts[0] != directory
            or ".." in path.parts or name != path.as_posix()
            or any(
                PureWindowsPath(part).is_reserved() or part.endswith((" ", "."))
                or any(char in '<>:"\\|?*' or ord(char) < 32 for char in part)
                for part in path.parts
            )
            or key in seen
        ):
            raise ValueError(f"Image path is unsafe or duplicated on Windows: {name!r}")
        seen.add(key)
        image = root.joinpath(*path.parts)
        if not image.is_file():
            raise ValueError(f"Missing image: {image}")
        yield image, name


def package_dataset(dataset, output):
    if output.exists():
        raise ValueError(f"Choose a new output directory: {output}")
    fields, labeled = read_csv(dataset / "train.csv")
    usable = [row for row in labeled if (row.get("is_valid") or "").strip().lower() != "false"]
    training = [row for row in usable if row.get("split") == "train"]
    validation = [row for row in usable if row.get("split") == "validation"]
    if not training or not validation or len(training) + len(validation) != len(usable):
        raise ValueError("Expected explicit train and validation assignments for all usable images")
    test_fields, test = read_csv(dataset / "test.csv")
    by_name = {name: path for path, name in image_paths(dataset, usable, "train")}
    test_images = list(image_paths(dataset, test, "test"))

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".image2gps-share-", dir=output.parent) as temp:
        staged = Path(temp) / "archives"
        staged.mkdir()
        for archive_name, csv_name, rows in (
            ("image2gps-train.zip", "training.csv", training),
            ("image2gps-validation.zip", "validation.csv", validation),
        ):
            print(f"Packing {len(rows):,} images into {archive_name}", flush=True)
            with ZipFile(staged / archive_name, "w", compression=ZIP_STORED, allowZip64=True) as archive:
                archive.writestr(csv_name, csv_text(fields, rows))
                for row in rows:
                    archive.write(by_name[row["image"]], row["image"])
                if csv_name == "validation.csv":
                    archive.writestr("test.csv", csv_text(test_fields, test))
                    for path, name in test_images:
                        archive.write(path, name)
                    for audit in ("exclusions.csv", "filter_summary.json"):
                        if (dataset / audit).is_file():
                            archive.write(dataset / audit, audit)
        staged.rename(output)
    print(f"Archives written to {output}")


def assemble_dataset(dataset):
    target = dataset / "train.csv"
    if target.exists():
        raise ValueError(f"{target} already exists")
    fields, training = read_csv(dataset / "training.csv")
    val_fields, validation = read_csv(dataset / "validation.csv")
    if (
        fields != val_fields or not training or not validation
        or any(row.get("split") != "train" for row in training)
        or any(row.get("split") != "validation" for row in validation)
    ):
        raise ValueError("The training and validation manifests have incompatible assignments or columns")
    _, test = read_csv(dataset / "test.csv")
    labeled = training + validation
    for _ in image_paths(dataset, labeled, "train"):
        pass
    for _ in image_paths(dataset, test, "test"):
        pass
    with target.open("x", encoding="utf-8", newline="") as output:
        output.write(csv_text(fields, labeled))
    print(f"Assembled {len(training):,} training, {len(validation):,} validation, and {len(test):,} test images in {dataset}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pack = commands.add_parser("pack")
    pack.add_argument("--data-dir", type=Path, required=True)
    pack.add_argument("--output", type=Path, required=True)
    assemble = commands.add_parser("assemble")
    assemble.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "pack":
            package_dataset(args.data_dir, args.output)
        else:
            assemble_dataset(args.data_dir)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
