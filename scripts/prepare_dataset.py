"""Export labels from SensorLogger videos and photo attempts, plus location-only test data."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
import csv
from datetime import datetime, timezone
import errno
from io import StringIO
from itertools import chain
import json
import math
import os
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory

from extract_frames_portable import extract_frames_portable


NS_PER_SECOND = 1_000_000_000
LOCATION_FIELDS = ("image", "latitude", "longitude")
TRAIN_FIELDS = LOCATION_FIELDS + (
    "heading_deg", "heading_sin", "heading_cos", "recording",
    "timestamp_ns", "video_pts_ns", "timestamp_source", "split_group",
    "location_timestamp_ns", "heading_timestamp_ns", "horizontal_accuracy_m", "location_source",
    "train_only", "is_valid", "invalid_reason", "motion_speed_m_s", "motion_tilt_deg",
)
EXTRACTOR = Path(__file__).with_name("extract_frames.swift")
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
ATTEMPT_COLUMNS = {
    "image_basename", "latitude", "longitude", "heading_true_deg", "photo_timestamp",
    "location_timestamp", "heading_timestamp", "horizontal_accuracy_m", "location_source",
}
PHOTO_SUFFIXES = {".jpg", ".jpeg", ".png"}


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

    def median_near(self, timestamp, radius_ns):
        left = bisect_left(self.times, timestamp - radius_ns)
        right = bisect_right(self.times, timestamp + radius_ns)
        return median(self.values[left:right]) if right > left else None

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


def motion_timelines(recording, location_rows):
    speeds = {}
    for row in location_rows:
        speed = float(row.get("speed") or -1)
        if math.isfinite(speed) and speed >= 0:
            speeds[int(row["time"])] = speed
    speed_timeline = Timeline(speeds, recording / "Location.csv") if speeds else None

    gravity_path = recording / "Gravity.csv"
    if not gravity_path.is_file():
        return speed_timeline, None
    gravity = []
    for row in read_csv(gravity_path):
        vector = tuple(float(row[axis]) for axis in ("x", "y", "z"))
        norm = math.hypot(*vector)
        if math.isfinite(norm) and norm > 0:
            gravity.append((int(row["time"]), tuple(value / norm for value in vector)))
    gravity.sort(key=lambda sample: sample[0])
    times = [time for time, _ in gravity]
    tilt = {}
    for timestamp, vector in gravity:
        target = timestamp - 200_000_000
        right = bisect_left(times, target)
        closest = min(range(max(0, right - 1), min(len(times), right + 1)),
                      key=lambda index: abs(times[index] - target))
        if abs(times[closest] - target) <= 25_000_000:
            dot = sum(a * b for a, b in zip(vector, gravity[closest][1]))
            tilt[timestamp] = math.degrees(math.acos(max(-1.0, min(1.0, dot))))
    tilt_timeline = Timeline(tilt, gravity_path) if tilt else None
    return speed_timeline, tilt_timeline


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


def cached_frames(cache, video, frame_dir, fps):
    source = cache / video.parent.parent.name / video.stem
    frame_dir.mkdir(parents=True)
    rows = read_csv(source / "frames.csv")
    if not rows:
        raise ValueError(f"{source}: empty frame cache")
    slot = 0
    for index, frame in enumerate(rows):
        name = f"frame_{index}.jpg"
        if frame["image"] != name:
            raise ValueError(f"{source}: expected cache entry {name}")
        if fps != "all":
            seconds = int(frame["video_pts_ns"]) / NS_PER_SECOND
            if seconds < slot / fps:
                continue
            slot = max(slot + 1, math.floor(seconds * fps) + 1)
            if frame["timestamp_source"] == "filename_pts_unmatched":
                raise ValueError(f"{video}: no capture timestamp within 20 ms of {name}")
        link_photo(source / name, frame_dir / name)
        yield frame


def export_recording(recording, videos, output, args, module_cache, *, train_only=False):
    metadata_path = recording / "Metadata.csv"
    metadata = read_csv(metadata_path)
    if (
        len(metadata) != 1
        or metadata[0].get("platform", "").lower() != "ios"
        or metadata[0].get("standardisation", "").lower() != "false"
    ):
        raise ValueError(f"{metadata_path}: expected an unstandardised iOS recording")

    location_path = recording / "Location.csv"
    location_rows = read_csv(location_path)
    gps = Timeline(
        (
            (int(row["time"]), location(row["latitude"], row["longitude"]))
            for row in location_rows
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
    speed, tilt = motion_timelines(recording, location_rows) if args.motion_mask else (None, None)
    for video in videos:
        relative_dir = Path("train") / recording.name / video.stem
        kept = decoded = 0
        rejected = Counter()
        capture_times = set()
        frame_rate = "all" if args.motion_mask else args.fps
        frame_dir = output / relative_dir
        if args.frame_cache:
            frames = cached_frames(args.frame_cache, video, frame_dir, frame_rate)
        elif args.video_backend == "swift":
            frames = extract_frames(video, frame_dir, frame_rate, module_cache)
        else:
            frames = extract_frames_portable(video, frame_dir, frame_rate)
        for frame in frames:
            decoded += 1
            image = relative_dir / frame["image"]
            timestamp = int(frame["timestamp_ns"])
            coordinates = gps.at(timestamp, args.max_gps_gap * NS_PER_SECOND, interpolate_location)
            pose = orientation.at(
                timestamp, args.max_orientation_gap * NS_PER_SECOND, interpolate_orientation
            )
            heading = camera_heading(pose, args.camera) if pose is not None else None
            speed_m_s = speed.median_near(timestamp, 1_500_000_000) if speed is not None else None
            tilt_deg = tilt.median_near(timestamp, 600_000_000) if tilt is not None else None
            reason = ""
            if frame["timestamp_source"] == "filename_pts_unmatched":
                reason = "unmatched_capture_timestamp"
            elif args.motion_mask and timestamp in capture_times:
                reason = "repeated_capture_timestamp"
            elif coordinates is None:
                reason = "gps_coverage"
            elif pose is None:
                reason = "orientation_coverage"
            elif heading is None:
                reason = "near_vertical_camera"
            elif args.motion_mask:
                if speed_m_s is not None and speed_m_s >= args.motion_speed:
                    reason = "gps_motion"
                elif tilt_deg is not None and tilt_deg >= args.motion_tilt:
                    reason = "camera_motion"
                elif speed_m_s is None and tilt_deg is None:
                    reason = "motion_unavailable"
            if frame["timestamp_source"] == "embedded":
                capture_times.add(timestamp)
            if reason:
                rejected[reason] += 1
                if not args.motion_mask:
                    (output / image).unlink()
                    continue
            else:
                kept += 1

            latitude, longitude = coordinates if coordinates is not None else (None, None)
            yield {
                **frame,
                "image": image.as_posix(),
                "latitude": latitude,
                "longitude": longitude,
                **(heading_target(heading) if heading is not None else {}),
                "recording": recording.name,
                "split_group": recording.name,
                "train_only": "true" if train_only else "",
                **({
                    "is_valid": "false" if reason else "true",
                    "invalid_reason": reason,
                    "motion_speed_m_s": speed_m_s,
                    "motion_tilt_deg": tilt_deg,
                } if args.motion_mask else {}),
            }
        detail = ", ".join(f"{reason}: {count}" for reason, count in rejected.items())
        suffix = f" ({detail})" if detail else ""
        action = "masked" if args.motion_mask else "skipped"
        print(f"{recording.name}/{video.name}: {decoded} decoded, {kept} valid, {sum(rejected.values())} {action}{suffix}",
              flush=True)
        if not decoded or (not kept and not args.motion_mask):
            raise ValueError(f"{video}: no usable video frames")


def heading_target(degrees):
    radians = math.radians(degrees)
    return {"heading_deg": degrees, "heading_sin": math.sin(radians), "heading_cos": math.cos(radians)}


def timestamp_ns(value):
    # Python 3.8 accepts offsets with fromisoformat but does not support a bare Z.
    parsed = datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
    if parsed.utcoffset() is None:
        raise ValueError(f"Expected a timezone in timestamp {value!r}")
    delta = parsed - EPOCH
    return (delta.days * 86400 + delta.seconds) * NS_PER_SECOND + delta.microseconds * 1000


def link_photo(source, destination):
    try:
        os.link(source, destination)
    except OSError as error:
        if error.errno not in (errno.EXDEV, errno.ENOTSUP) and getattr(error, "winerror", None) not in (1, 17, 50):
            raise
        shutil.copyfile(source, destination)


def export_attempts(attempts, train_dir, output):
    total = missing_csv = missing_photo = unlabeled = 0
    for attempt in attempts:
        metadata = attempt / "measurements.csv"
        if not metadata.is_file():
            print(f"Skipping {attempt.relative_to(train_dir)}: missing measurements.csv", file=sys.stderr)
            missing_csv += 1
            continue

        relative = attempt.relative_to(train_dir)
        images = {}
        for image in sorted(attempt.iterdir()):
            if image.is_file() and image.suffix.lower() in PHOTO_SUFFIXES:
                if image.stem in images:
                    raise ValueError(f"{attempt}: more than one image with basename {image.stem!r}")
                images[image.stem] = image
        seen = set()
        with metadata.open(encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            missing = ATTEMPT_COLUMNS.difference(reader.fieldnames or ())
            if missing:
                raise ValueError(f"{metadata}: missing columns {', '.join(sorted(missing))}")
            for row in reader:
                try:
                    basename = row["image_basename"].strip()
                    if not basename or basename in seen:
                        raise ValueError(f"empty or duplicate image_basename {basename!r}")
                    seen.add(basename)
                    if basename not in images:
                        print(f"Skipping {relative}/{basename}: image missing", file=sys.stderr)
                        missing_photo += 1
                        continue
                    latitude, longitude = location(row["latitude"], row["longitude"])
                    heading = float(row["heading_true_deg"])
                    if not 0 <= heading <= 360:
                        raise ValueError(f"invalid true heading {heading}")
                    photo_time = timestamp_ns(row["photo_timestamp"])
                    gps_time = timestamp_ns(row["location_timestamp"])
                    heading_time = timestamp_ns(row["heading_timestamp"])
                    accuracy = row["horizontal_accuracy_m"].strip()
                    if accuracy and accuracy.lower() != "unknown":
                        accuracy = float(accuracy)
                        if not math.isfinite(accuracy) or accuracy < 0:
                            raise ValueError(f"invalid horizontal accuracy {accuracy}")
                    else:
                        accuracy = ""
                except (AttributeError, TypeError, ValueError) as error:
                    raise ValueError(f"{metadata}:{reader.line_num}: {error}") from error

                original = images[basename]
                image = Path("train") / relative / original.name
                destination = output / image
                destination.parent.mkdir(parents=True, exist_ok=True)
                link_photo(original, destination)
                total += 1
                yield {
                    "image": image.as_posix(),
                    "latitude": latitude,
                    "longitude": longitude,
                    **heading_target(heading % 360),
                    "recording": relative.as_posix(),
                    "split_group": f"site/{relative.parent.name}" if len(relative.parts) >= 3 else relative.as_posix(),
                    "timestamp_ns": photo_time,
                    "timestamp_source": "measurements.csv",
                    "location_timestamp_ns": gps_time,
                    "heading_timestamp_ns": heading_time,
                    "horizontal_accuracy_m": accuracy,
                    "location_source": row["location_source"],
                }
        extra = sorted(images.keys() - seen)
        if extra:
            print(f"Skipping unlabeled images in {relative}: {', '.join(extra)}", file=sys.stderr)
            unlabeled += len(extra)
    if attempts:
        print(
            f"Photo attempts: {total} labeled photos, {missing_csv} folders without CSVs, "
            f"{missing_photo} missing photos, {unlabeled} unlabeled photos in CSV-backed folders"
        )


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


def copy_manifest_images(source, output, rows, directory):
    seen = set()
    for row in rows:
        relative = Path(row["image"])
        if (
            relative.is_absolute() or len(relative.parts) < 2
            or relative.parts[0] != directory or ".." in relative.parts or relative in seen
        ):
            raise ValueError(f"{source}: invalid or duplicate image path {row['image']!r}")
        seen.add(relative)
        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        link_photo(source / relative, destination)


def copy_filter_audit(source, output, added):
    exclusions = source / "exclusions.csv"
    if exclusions.is_file():
        shutil.copyfile(exclusions, output / exclusions.name)
    summary_path = source / "filter_summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary["training_input"] += len(added)
        summary["training_retained"] += len(added)
        summary["appended_video_frames"] = summary.get("appended_video_frames", 0) + len(added)
        summary["masked_video_frames"] = summary.get("masked_video_frames", 0) + sum(
            row.get("is_valid") == "false" for row in added
        )
        (output / summary_path.name).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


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
    parser.add_argument("--frame-cache", type=Path, help="use predecoded frames and timestamps")
    parser.add_argument("--video-backend", choices=("pyav", "swift"), default="pyav",
                        help="decode videos with PyAV (default) or macOS Swift")
    parser.add_argument("--video-recording", action="append", help="limit video export to this recording directory name")
    parser.add_argument(
        "--append-videos-to", type=Path, metavar="DATASET",
        help="extend an existing processed dataset with new video recordings marked train-only",
    )
    parser.add_argument("--fps", type=positive_number, default=1.0)
    parser.add_argument("--motion-mask", action="store_true", help="extract all native video frames and flag transit or unusable frames")
    parser.add_argument("--motion-speed", type=positive_number, default=0.8, help="motion threshold for nearby median GPS speed in m/s")
    parser.add_argument("--motion-tilt", type=positive_number, default=3.0, help="motion threshold for nearby median 0.2 s tilt change in degrees")
    parser.add_argument("--max-gps-gap", type=positive_number, default=3.0, help="seconds")
    parser.add_argument("--max-orientation-gap", type=positive_number, default=0.25, help="seconds")
    parser.add_argument("--camera", choices=("rear", "front"), default="rear")
    args = parser.parse_args()

    try:
        output = args.output.resolve()
        if output.exists():
            raise ValueError(f"Output already exists: {output}. Choose a new --output directory.")
        base = args.append_videos_to
        existing = read_csv(base / "train.csv") if base is not None else []
        if base is not None and not existing:
            raise ValueError(f"{base / 'train.csv'}: empty training manifest")
        processed_clips = {Path(row["image"]).parent for row in existing}
        videos_by_recording = {}
        for video in sorted(args.train_dir.glob("*/Camera/*.mp4")):
            recording = video.parent.parent
            if args.video_recording and recording.name not in args.video_recording:
                continue
            if Path("train") / recording.name / video.stem not in processed_clips:
                videos_by_recording.setdefault(recording, []).append(video)
        if args.video_recording and (missing := set(args.video_recording).difference(
            recording.name for recording in videos_by_recording
        )):
            raise ValueError(f"No unprocessed MP4 for video recording(s): {', '.join(sorted(missing))}")
        attempts = (
            sorted(path for path in args.train_dir.rglob("attempt_*") if path.is_dir())
            if base is None else []
        )
        if base is not None and not videos_by_recording:
            raise ValueError(f"No new SensorLogger videos in {args.train_dir} to append")
        if not videos_by_recording and not attempts:
            raise ValueError(f"No SensorLogger videos or photo attempt folders in {args.train_dir}")
        if videos_by_recording and not args.frame_cache and args.video_backend == "swift":
            if sys.platform != "darwin" or shutil.which("swift") is None:
                raise ValueError("Swift extraction requires macOS and Swift. Use the PyAV backend on Windows or Linux.")

        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".image2gps-", dir=output.parent) as temp:
            work = Path(temp)
            staged = work / "dataset"
            staged.mkdir()
            if base is None:
                write_csv(staged / "test.csv", LOCATION_FIELDS, export_test(args.test_dir, staged))
            else:
                copy_manifest_images(base, staged, existing, "train")
                copy_manifest_images(base, staged, read_csv(base / "test.csv"), "test")
                shutil.copyfile(base / "test.csv", staged / "test.csv")
                print(f"Appending {sum(map(len, videos_by_recording.values()))} train-only videos", flush=True)

            video_rows = (
                row
                for recording, videos in videos_by_recording.items()
                for row in export_recording(
                    recording, videos, staged, args, work / "swift-cache", train_only=base is not None,
                )
            )
            if base is None:
                train_rows = chain(video_rows, export_attempts(attempts, args.train_dir, staged))
                first = next(train_rows, None)
                if first is None:
                    raise ValueError("No training images with both GPS and heading")
                write_csv(staged / "train.csv", TRAIN_FIELDS, chain((first,), train_rows))
            else:
                added = list(video_rows)
                fields = tuple(dict.fromkeys((*existing[0].keys(), *TRAIN_FIELDS)))
                if any(row.get("split") for row in existing):
                    for row in added:
                        row["split"] = "train"
                write_csv(staged / "train.csv", fields, chain(existing, added))
                copy_filter_audit(base, staged, added)
            staged.rename(output)
        print(f"Dataset written to {output}")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
