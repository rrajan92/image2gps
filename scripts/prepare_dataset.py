"""Export aligned SensorLogger image labels and a location-only test manifest."""

import argparse
from bisect import bisect_left
import csv
from io import StringIO
import math
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


NS_PER_SECOND = 1_000_000_000
LOCATION_FIELDS = ("image", "latitude", "longitude")
TRAIN_FIELDS = LOCATION_FIELDS + (
    "heading_deg", "heading_sin", "heading_cos", "recording",
    "timestamp_ns", "video_pts_ns", "timestamp_source",
)
EXTRACTOR = Path(__file__).with_name("extract_frames.swift")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def location(latitude, longitude):
    latitude, longitude = float(latitude), float(longitude)
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise ValueError(f"Invalid coordinates ({latitude}, {longitude})")
    return latitude, longitude


def unit_quaternion(values):
    norm = math.hypot(*values)
    if not math.isfinite(norm) or norm == 0:
        raise ValueError("Invalid orientation quaternion")
    return tuple(value / norm for value in values)


class Timeline:
    def __init__(self, samples, path):
        unique = dict(samples)
        if not unique:
            raise ValueError(f"No usable samples in {path}")
        self.times = sorted(unique)
        self.values = [unique[time] for time in self.times]

    def at(self, timestamp, max_gap_ns, interpolate):
        right = bisect_left(self.times, timestamp)
        if right < len(self.times) and self.times[right] == timestamp:
            return self.values[right]
        if right == 0 or right == len(self.times):
            return None
        gap = self.times[right] - self.times[right - 1]
        if gap > max_gap_ns:
            return None
        fraction = (timestamp - self.times[right - 1]) / gap
        return interpolate(self.values[right - 1], self.values[right], fraction)


def interpolate_location(left, right, fraction):
    lat1, lon1 = left
    lat2, lon2 = right
    longitude_delta = (lon2 - lon1 + 180) % 360 - 180
    return lat1 + (lat2 - lat1) * fraction, (lon1 + longitude_delta * fraction + 180) % 360 - 180


def interpolate_orientation(left, right, fraction):
    # q and -q are the same pose. Choose the short arc before interpolating.
    if sum(a * b for a, b in zip(left, right)) < 0:
        right = tuple(-value for value in right)
    return unit_quaternion(tuple(a + (b - a) * fraction for a, b in zip(left, right)))


def camera_heading(quaternion, camera):
    x, y, z, w = quaternion
    # Native Core Motion rotates device axes into north, west, up. The
    # rear camera points along device -Z, the front along +Z.
    north = -2 * (x * z + w * y)
    east = 2 * (y * z - w * x)
    if camera == "front":
        north, east = -north, -east
    if math.hypot(north, east) < 0.1:
        return None
    return math.degrees(math.atan2(east, north)) % 360


def extract_frames(video, frame_dir, fps, module_cache):
    frame_dir.mkdir(parents=True)
    result = subprocess.run(
        [
            "swift", "-module-cache-path", str(module_cache), str(EXTRACTOR),
            str(video), str(frame_dir), str(fps),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise ValueError(f"{video}: {result.stderr.strip()}")
    return csv.DictReader(StringIO(result.stdout))


def export_recording(recording, videos, output, args, module_cache):
    metadata_path = recording / "Metadata.csv"
    metadata = read_csv(metadata_path)
    if (
        len(metadata) != 1
        or metadata[0].get("platform", "").lower() != "ios"
        or metadata[0].get("standardisation", "").lower() != "false"
    ):
        raise ValueError(f"{metadata_path}: expected an unstandardised iOS recording")

    location_path = recording / "Location.csv"
    gps = Timeline(
        (
            (int(row["time"]), location(row["latitude"], row["longitude"]))
            for row in read_csv(location_path)
            if float(row.get("horizontalAccuracy") or 0) >= 0
        ),
        location_path,
    )
    orientation_path = recording / "Orientation.csv"
    orientation = Timeline(
        (
            (
                int(row["time"]),
                unit_quaternion(tuple(float(row[field]) for field in ("qx", "qy", "qz", "qw"))),
            )
            for row in read_csv(orientation_path)
        ),
        orientation_path,
    )
    for video in videos:
        relative_dir = Path("train") / recording.name / video.stem
        kept = skipped = 0
        for frame in extract_frames(video, output / relative_dir, args.fps, module_cache):
            image = relative_dir / frame["image"]
            timestamp = int(frame["timestamp_ns"])
            coordinates = gps.at(timestamp, args.max_gps_gap * NS_PER_SECOND, interpolate_location)
            pose = orientation.at(
                timestamp, args.max_orientation_gap * NS_PER_SECOND, interpolate_orientation
            )
            heading = camera_heading(pose, args.camera) if pose is not None else None
            if coordinates is None or heading is None:
                (output / image).unlink()
                skipped += 1
                continue
            kept += 1
            latitude, longitude = coordinates
            radians = math.radians(heading)
            yield {
                **frame,
                "image": image.as_posix(),
                "latitude": latitude,
                "longitude": longitude,
                "heading_deg": heading,
                "heading_sin": math.sin(radians),
                "heading_cos": math.cos(radians),
                "recording": recording.name,
            }
        print(f"{recording.name}/{video.name}: {kept} labeled frames, {skipped} skipped")
        if not kept:
            raise ValueError(f"{video}: no frames have both usable GPS and heading")


def export_test(test_dir, output):
    (output / "test").mkdir()
    images = set()
    for row in read_csv(test_dir / "metadata.csv"):
        filename = row["file_name"]
        source = test_dir / filename
        if Path(filename).name != filename or filename in images or not source.is_file():
            raise ValueError(f"{test_dir / 'metadata.csv'}: invalid or duplicate image {filename!r}")
        images.add(filename)
        latitude, longitude = location(row["Latitude"], row["Longitude"])
        image = Path("test") / filename
        shutil.copyfile(source, output / image)
        yield {"image": image.as_posix(), "latitude": latitude, "longitude": longitude}
    if not images:
        raise ValueError(f"No test images listed in {test_dir / 'metadata.csv'}")


def positive_number(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive number")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, default=Path("data/train"))
    parser.add_argument("--test-dir", type=Path, default=Path("data/test"))
    parser.add_argument("--output", type=Path, default=Path("data/processed"))
    parser.add_argument("--fps", type=positive_number, default=1.0)
    parser.add_argument("--max-gps-gap", type=positive_number, default=3.0, help="seconds")
    parser.add_argument("--max-orientation-gap", type=positive_number, default=0.25, help="seconds")
    parser.add_argument("--camera", choices=("rear", "front"), default="rear")
    args = parser.parse_args()

    try:
        if sys.platform != "darwin" or shutil.which("swift") is None:
            raise ValueError("Frame extraction requires macOS and Swift (Xcode Command Line Tools)")
        output = args.output.resolve()
        if output.exists():
            raise ValueError(f"Output already exists: {output}. Choose a new --output directory.")
        videos_by_recording = {}
        for video in sorted(args.train_dir.glob("*/Camera/*.mp4")):
            videos_by_recording.setdefault(video.parent.parent, []).append(video)
        if not videos_by_recording:
            raise ValueError(f"No recordings matching */Camera/*.mp4 in {args.train_dir}")

        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".image2gps-", dir=output.parent) as temp:
            work = Path(temp)
            staged = work / "dataset"
            staged.mkdir()
            write_csv(staged / "test.csv", LOCATION_FIELDS, export_test(args.test_dir, staged))
            train_rows = (
                row
                for recording, videos in videos_by_recording.items()
                for row in export_recording(recording, videos, staged, args, work / "swift-cache")
            )
            write_csv(staged / "train.csv", TRAIN_FIELDS, train_rows)
            staged.rename(output)
        print(f"Dataset written to {output}")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
