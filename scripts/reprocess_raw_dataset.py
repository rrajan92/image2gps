"""Reproduce the fixed A/B dataset from the original captures or an extracted raw archive."""

import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from filter_dataset import DEFAULT_BOUNDS, DEFAULT_REVIEW, filter_dataset
from holdout_photo_sessions import export_split
from prepare_dataset import positive_number


LEGACY_RECORDING = "University_of_Pennsylvania-2026-11-24_22-28-28"


def reprocess(args):
    output = args.output.resolve()
    if output.exists():
        raise ValueError(f"Choose a new output directory: {output}")
    root = args.raw_dir
    for directory in ("train", "test"):
        if not (root / directory).is_dir():
            raise ValueError(f"Missing {root / directory}. Extract the portable raw archive first.")
    prepare = [
        sys.executable, str(Path(__file__).with_name("prepare_dataset.py")),
        "--train-dir", str(root / "train"), "--test-dir", str(root / "test"),
    ]
    cache = root / "frame-cache"
    if args.video_backend:
        prepare.extend(("--video-backend", args.video_backend))
    elif cache.is_dir():
        prepare.extend(("--frame-cache", str(cache)))

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".image2gps-reprocess-", dir=output.parent) as temp:
        work = Path(temp)
        base = work / "base"
        expanded = work / "expanded"
        subprocess.run(
            [*prepare, "--output", str(base), "--video-recording", LEGACY_RECORDING],
            check=True,
        )
        if not args.skip_filter:
            filtered = work / "filtered"
            filter_dataset(base, filtered, args.bounds, args.review)
            base = filtered
        video_options = ["--fps", str(args.fps)]
        if not args.skip_motion_mask:
            video_options = [
                "--motion-mask", "--motion-speed", str(args.motion_speed),
                "--motion-tilt", str(args.motion_tilt),
            ]
        subprocess.run(
            [*prepare, "--append-videos-to", str(base), "--output", str(expanded), *video_options],
            check=True,
        )
        export_split(expanded, output, args.validation_a, args.validation_b)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video-backend", choices=("pyav", "swift"),
                        help="decode the original videos even when an extracted frame cache exists")
    parser.add_argument("--bounds", type=float, nargs=4, default=DEFAULT_BOUNDS,
                        metavar=("SOUTH", "WEST", "NORTH", "EAST"))
    parser.add_argument("--review", type=Path, default=DEFAULT_REVIEW)
    parser.add_argument("--skip-filter", action="store_true")
    parser.add_argument("--motion-speed", type=positive_number, default=0.8)
    parser.add_argument("--motion-tilt", type=positive_number, default=3.0)
    parser.add_argument("--skip-motion-mask", action="store_true")
    parser.add_argument("--fps", type=positive_number, default=1.0,
                        help="sample the newer clips at this rate with --skip-motion-mask")
    parser.add_argument("--validation-a", default="2026-11-14_cloudy-evening_A")
    parser.add_argument("--validation-b", default="2026-11-19_sunny-afternoon_B")
    args = parser.parse_args()
    south, west, north, east = args.bounds
    if not (-90 <= south < north <= 90 and -180 <= west < east <= 180):
        parser.error("bounds must form a valid south, west, north, east rectangle")
    try:
        reprocess(args)
    except subprocess.CalledProcessError as error:
        parser.exit(1, f"error: dataset preparation exited with status {error.returncode}\n")
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
