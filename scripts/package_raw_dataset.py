"""Create a ZIP64 of the source captures and an unfiltered video decode cache."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_STORED, ZipFile

from extract_frames_portable import extract_frames_portable
from prepare_dataset import extract_frames, write_csv


FRAME_FIELDS = ("image", "video_pts_ns", "timestamp_ns", "timestamp_source")


def package_raw_dataset(data_dir, output, video_backend):
    if output.exists():
        raise ValueError(f"Choose a new output file: {output}")
    for directory in ("train", "test"):
        if not (data_dir / directory).is_dir():
            raise ValueError(f"Missing source directory: {data_dir / directory}")
    videos = sorted((data_dir / "train").glob("*/Camera/*.mp4"))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".image2gps-raw-", dir=output.parent) as temp:
        work = Path(temp)
        staged = work / output.name
        with ZipFile(staged, "w", compression=ZIP_STORED, allowZip64=True) as archive:
            for video in videos:
                recording = video.parent.parent.name
                print(f"Caching every decoded frame of {recording}/{video.name}", flush=True)
                relative = Path("frame-cache") / recording / video.stem
                frames = work / relative
                rows = (
                    extract_frames(video, frames, "all", work / "swift-cache")
                    if video_backend == "swift" else extract_frames_portable(video, frames, "all")
                )
                # Exhaust the decoder before opening the manifest in its output directory.
                write_csv(frames / "frames.csv", FRAME_FIELDS, list(rows))
                for item in sorted(frames.iterdir()):
                    archive.write(item, (relative / item.name).as_posix())
            for directory in ("train", "test"):
                print(f"Adding original {directory} files", flush=True)
                for item in sorted((data_dir / directory).rglob("*")):
                    if item.is_file() and item.name != ".DS_Store":
                        archive.write(item, item.relative_to(data_dir).as_posix())
        staged.rename(output)
    print(f"Raw dataset archive written to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video-backend", choices=("pyav", "swift"), default="pyav")
    args = parser.parse_args()
    try:
        package_raw_dataset(args.data_dir, args.output, args.video_backend)
    except (OSError, ValueError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
