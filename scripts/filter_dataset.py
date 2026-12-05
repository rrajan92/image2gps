"""Create a filtered training dataset and a per-image exclusion audit."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from PIL import Image


# Includes the contiguous survey footprint, with a margin for GPS noise.
DEFAULT_BOUNDS = (39.95030, -75.19275, 39.95295, -75.18995)
DEFAULT_REVIEW = Path(__file__).resolve().parents[1] / "config" / "filter_exclusions.csv"


def read_manifest(manifest, required):
    with manifest.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        fields = reader.fieldnames or []
        if missing := required.difference(fields):
            raise ValueError(f"{manifest}: missing columns {', '.join(sorted(missing))}")
        return fields, list(reader)


def write_manifest(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def link_image(source, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, dest)
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise
        shutil.copyfile(source, dest)


def checked_path(name, kind):
    path = Path(name)
    if path.is_absolute() or ".." in path.parts or len(path.parts) < 2 or path.parts[0] != kind:
        raise ValueError(f"Invalid {kind} image path {name!r}")
    return path


def read_review(path):
    _, rows = read_manifest(path, {"image", "recording", "detail"})
    reviewed = {}
    for row in rows:
        image, recording, detail = (row[key].strip() for key in ("image", "recording", "detail"))
        if bool(image) == bool(recording) or not detail:
            raise ValueError(f"{path}: use exactly one image or recording and give a reason")
        key = ("image", image) if image else ("recording", recording)
        if key in reviewed:
            raise ValueError(f"{path}: duplicate review entry for {key[1]}")
        reviewed[key] = detail
    return reviewed


def label_issue(row, bounds):
    south, west, north, east = bounds
    try:
        latitude, longitude, heading, sine, cosine = (
            float(row[key]) for key in ("latitude", "longitude", "heading_deg", "heading_sin", "heading_cos")
        )
        timestamp = int(row["timestamp_ns"])
        if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
            return "invalid_gps", "Latitude or longitude is out of range."
        if not (0 <= heading < 360 and math.isfinite(sine) and math.isfinite(cosine)):
            return "invalid_heading", "Heading or heading vector is invalid."
        angle = math.radians(heading)
        if not (math.isclose(sine, math.sin(angle), abs_tol=0.001)
                and math.isclose(cosine, math.cos(angle), abs_tol=0.001)):
            return "invalid_heading", "The heading angle and unit vector disagree."
        if not row["recording"] or timestamp <= 0:
            return "invalid_measurement", "Missing recording or invalid photo timestamp."
        for key in ("location_timestamp_ns", "heading_timestamp_ns"):
            if row.get(key) and not 0 < int(row[key]) <= timestamp:
                return "invalid_measurement", f"{key} falls outside the capture timeline."
        accuracy = row.get("horizontal_accuracy_m")
        if accuracy and accuracy.lower() != "unknown" and not 0 <= float(accuracy) < math.inf:
            return "invalid_measurement", "Horizontal accuracy must be a finite nonnegative distance."
    except (TypeError, ValueError):
        return "invalid_measurement", "Invalid numeric field."
    if not (south <= latitude <= north and west <= longitude <= east):
        return "outside_bounds", "GPS fix is outside the campus filtering rectangle."
    return None


def image_issue(path):
    try:
        with Image.open(path) as source:
            if min(source.size) < 2:
                return "invalid_image", "Image dimensions are invalid."
            # Decode a reduced JPEG before screening for blank images.
            source.draft("L", (128, 128))
            source.thumbnail((128, 128))
            histogram = source.convert("L").histogram()
            pixels = sum(histogram)
            if max(histogram) == pixels or max(sum(histogram[:8]), sum(histogram[248:])) / pixels >= 0.995:
                return "blank_image", "Image is flat or over 99.5% clipped to black or white."
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        return "unreadable_image", str(error)
    return None


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.digest()


def filter_dataset(source, output, bounds, review_file):
    if output.exists():
        raise ValueError(f"Output already exists: {output}. Choose a new --output directory.")
    fields, train = read_manifest(source / "train.csv", {
        "image", "latitude", "longitude", "heading_deg", "heading_sin", "heading_cos", "recording", "timestamp_ns",
    })
    _, test = read_manifest(source / "test.csv", {"image"})
    if len({row["image"] for row in train}) != len(train):
        raise ValueError("Training manifest has duplicate image paths. Resolve the conflicting rows first.")
    reviewed = read_review(review_file)
    issues = {}
    candidates = {}
    sizes = defaultdict(list)
    for row in test:
        path = checked_path(row["image"], "test")
        sizes[(source / path).stat().st_size].append(path)

    for row in train:
        name = row["image"]
        relative = checked_path(name, "train")
        issue = label_issue(row, bounds)
        detail = reviewed.get(("image", name)) or reviewed.get(("recording", row["recording"]))
        if issue is not None:
            issues[name] = issue
        elif detail:
            issues[name] = ("visual_review", detail)
        else:
            try:
                size = (source / relative).stat().st_size
            except FileNotFoundError:
                issues[name] = ("unreadable_image", "Image file is missing.")
                continue
            sizes[size].append(relative)
            candidates[name] = source / relative

    with ThreadPoolExecutor(max_workers=6) as workers:
        for name, issue in zip(candidates, workers.map(image_issue, candidates.values())):
            if issue is not None:
                issues[name] = issue
    for paths in sizes.values():
        if len(paths) < 2:
            continue
        first_by_digest = {}
        for path in paths:
            name = path.as_posix()
            if name in issues:
                continue
            digest = file_digest(source / path)
            if digest in first_by_digest and path.parts[0] == "train":
                issues[name] = ("exact_duplicate", f"Same file bytes as {first_by_digest[digest]}.")
            else:
                first_by_digest.setdefault(digest, name)

    kept = [row for row in train if row["image"] not in issues]
    excluded = []
    for row in train:
        if issue := issues.get(row["image"]):
            reason, detail = issue
            excluded.append({**row, "exclusion_reason": reason, "detail": detail})
    if not kept:
        raise ValueError("The filter excludes every training image.")
    summary = {
        "bounds": dict(zip(("south", "west", "north", "east"), bounds)),
        "training_input": len(train),
        "training_retained": len(kept),
        "test_retained": len(test),
        "excluded_by_reason": dict(Counter(row["exclusion_reason"] for row in excluded)),
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".image2gps-filter-", dir=output.parent) as scratch:
        staged = Path(scratch) / "dataset"
        staged.mkdir()
        for row in kept + test:
            relative = Path(row["image"])
            link_image(source / relative, staged / relative)
        write_manifest(staged / "train.csv", fields, kept)
        shutil.copyfile(source / "test.csv", staged / "test.csv")
        write_manifest(staged / "exclusions.csv", fields + ["exclusion_reason", "detail"], excluded)
        (staged / "filter_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        staged.rename(output)

    print(f"Retained {len(kept)} of {len(train)} training images and all {len(test)} test images.")
    for reason, count in sorted(summary["excluded_by_reason"].items()):
        print(f"  {reason}: {count}")
    print(f"Filtered dataset written to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/processed"))
    parser.add_argument("--output", type=Path, default=Path("data/processed-filtered"))
    parser.add_argument("--bounds", type=float, nargs=4, default=DEFAULT_BOUNDS,
                        metavar=("SOUTH", "WEST", "NORTH", "EAST"))
    parser.add_argument("--review", type=Path, default=DEFAULT_REVIEW, help="CSV of reviewed exclusions")
    args = parser.parse_args()

    south, west, north, east = args.bounds
    if not (-90 <= south < north <= 90 and -180 <= west < east <= 180):
        parser.error("bounds must form a valid south, west, north, east rectangle")
    try:
        filter_dataset(args.input.resolve(), args.output.resolve(), args.bounds, args.review)
    except (OSError, ValueError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
