"""Decode SensorLogger MP4s with PyAV and preserve their embedded capture clock."""

from bisect import bisect_left
from fractions import Fraction
from io import BytesIO
import math
import struct


NS = 1_000_000_000
CAPTURE_KEY = b"mdtasensor_logger.epoch_timestamp"
CAPTURE_TOLERANCE_NS = 20_000_000


def boxes(source, start, end):
    """Yield ISO BMFF box type and payload bounds without loading media data."""
    while start < end:
        source.seek(start)
        header = source.read(8)
        if len(header) != 8:
            raise ValueError("Truncated MP4 box header")
        size, kind = struct.unpack(">I4s", header)
        header_size = 8
        if size == 1:
            size = int.from_bytes(source.read(8), "big")
            header_size = 16
        elif size == 0:
            size = end - start
        if size < header_size or start + size > end:
            raise ValueError(f"Invalid MP4 box size for {kind!r}")
        yield kind, start + header_size, start + size
        start += size


def children(source, bounds, skip=0):
    if bounds is None:
        return {}
    return {kind: (start, end) for kind, start, end in boxes(source, bounds[0] + skip, bounds[1])}


def data_at(source, bounds):
    source.seek(bounds[0])
    return source.read(bounds[1] - bounds[0])


def edit_duration(source, track, time_scale):
    edit = children(source, track.get(b"edts")).get(b"elst")
    if edit is None:
        return None
    data = data_at(source, edit)
    version, count = data[0], int.from_bytes(data[4:8], "big")
    entry = struct.Struct(">Qqi" if version == 1 else ">Iii")
    if version not in (0, 1) or len(data) != 8 + count * entry.size:
        raise ValueError("Malformed MP4 edit list")
    duration = 0
    for length, _, rate in entry.iter_unpack(data[8:]):
        if rate != 65536:
            raise ValueError("MP4 edits must use normal playback speed")
        duration += length
    return Fraction(duration, time_scale) if duration else None


def track_metadata(video, video_id):
    """Find the timed metadata key ID and the video presentation duration."""
    with video.open("rb") as source:
        top = children(source, (0, video.stat().st_size))
        movie = top.get(b"moov")
        if movie is None:
            raise ValueError("Missing MP4 movie box")
        header = children(source, movie)[b"mvhd"]
        data = data_at(source, header)
        scale_offset = 20 if data[0] == 1 else 12
        time_scale = int.from_bytes(data[scale_offset:scale_offset + 4], "big")
        if not time_scale:
            raise ValueError("Missing MP4 movie time scale")
        capture_keys = {}
        duration = None
        for kind, start, end in boxes(source, *movie):
            if kind != b"trak":
                continue
            track = children(source, (start, end))
            data = data_at(source, track[b"tkhd"])
            id_offset = 20 if data[0] == 1 else 12
            track_id = int.from_bytes(data[id_offset:id_offset + 4], "big")
            if track_id == video_id:
                duration = edit_duration(source, track, time_scale)
                continue
            media = children(source, track.get(b"mdia"))
            media_info = children(source, media.get(b"minf"))
            table = children(source, media_info.get(b"stbl"))
            formats = children(source, table.get(b"stsd"), skip=8)
            metadata = children(source, formats.get(b"mebx"), skip=8)
            for key_id, descriptor in children(source, metadata.get(b"keys")).items():
                items = children(source, descriptor)
                key = items.get(b"keyd")
                if key is not None and data_at(source, key) == CAPTURE_KEY:
                    capture_keys[track_id] = key_id
        return capture_keys, duration


def nanoseconds(timestamp):
    value = timestamp * NS
    return int(value + Fraction(1, 2) if value >= 0 else value - Fraction(1, 2))


def capture_times(container, keys):
    streams = [stream for stream in container.streams.data if stream.id in keys]
    if len(streams) != len(keys):
        raise ValueError("Cannot read the SensorLogger timed metadata track")
    captures = []
    if not streams:
        return captures
    for packet in container.demux(streams):
        if not packet.size:
            continue
        data = BytesIO(bytes(packet))
        for key, start, end in boxes(data, 0, packet.size):
            if key != keys[packet.stream.id]:
                continue
            value = data_at(data, (start, end))
            if len(value) != 8 or packet.pts is None or not packet.time_base:
                raise ValueError("Invalid SensorLogger timed metadata sample")
            epoch = int.from_bytes(value, "big", signed=True)
            if epoch <= 0:
                raise ValueError("Invalid SensorLogger epoch timestamp")
            captures.append((nanoseconds(packet.pts * packet.time_base), epoch))
    if not captures:
        raise ValueError("The SensorLogger timing track has no capture timestamps")
    return sorted(captures)


def timed_frames(container, stream, duration):
    first = True
    previous = None
    for frame in container.decode(stream):
        if frame.pts is None or not frame.time_base or frame.is_corrupt:
            raise ValueError("Video frame is corrupt or has no presentation timestamp")
        pts = frame.pts * frame.time_base
        if duration is not None:
            # Keep the frame overlapping the start, skip preroll and clip the edit end.
            if pts >= duration:
                break
            if pts < 0:
                if pts + frame.duration * frame.time_base <= 0:
                    continue
                pts = Fraction(0)
            if first and pts > 0:
                # Match the empty leading edit in the original exporter.
                yield Fraction(0), frame, True
        if previous is not None and pts <= previous:
            raise ValueError("Expected increasing video presentation timestamps")
        yield pts, frame, False
        first = False
        previous = pts


def extract_frames_portable(video, output, fps):
    try:
        import av
        from PIL import Image
    except ImportError as error:
        raise ValueError("Install video processing dependencies with pip install -r requirements-processing.txt") from error

    if len(video.stem) != 13 or not video.stem.isascii() or not video.stem.isdecimal():
        raise ValueError("Expected an epoch-millisecond MP4 filename")
    filename_epoch = int(video.stem) * 1_000_000
    if filename_epoch < 10**18:
        raise ValueError("Expected an epoch-millisecond MP4 filename")
    options = {"advanced_editlist": "0"}
    try:
        with av.open(str(video), options=options) as container:
            if not container.streams.video:
                raise ValueError("No video track")
            keys, duration = track_metadata(video, container.streams.video[0].id)
            captures = capture_times(container, keys)
        capture_pts = [pts for pts, _ in captures]
        output.mkdir(parents=True)
        with av.open(str(video), options=options) as container:
            stream = container.streams.video[0]
            start = None
            slot = 0
            rotations = {
                90: Image.Transpose.ROTATE_90,
                180: Image.Transpose.ROTATE_180,
                270: Image.Transpose.ROTATE_270,
            }
            for index, (pts, frame, blank) in enumerate(timed_frames(container, stream, duration)):
                if start is None:
                    start = pts
                elapsed = pts - start
                if fps != "all":
                    seconds = float(elapsed)
                    if seconds < slot / fps:
                        continue
                    slot = max(slot + 1, math.floor(seconds * fps) + 1)
                relative_ns = nanoseconds(elapsed)
                epoch = filename_epoch + relative_ns
                source = "filename_pts"
                if captures:
                    timestamp = nanoseconds(pts)
                    right = bisect_left(capture_pts, timestamp)
                    candidates = range(max(0, right - 1), min(len(captures), right + 1))
                    best = min(candidates, key=lambda i: abs(capture_pts[i] - timestamp))
                    first_capture = index == 0 and abs(captures[0][1] - filename_epoch) <= 1_000_000
                    if first_capture:
                        best = 0
                    if first_capture or abs(capture_pts[best] - timestamp) <= CAPTURE_TOLERANCE_NS:
                        epoch = captures[best][1]
                        source = "embedded"
                    elif fps == "all":
                        source = "filename_pts_unmatched"
                    else:
                        raise ValueError(f"No capture timestamp within 20 ms of frame {index}")
                image = Image.new("RGB", (frame.width, frame.height)) if blank else frame.to_image()
                rotation = frame.rotation % 360
                if rotation:
                    if rotation not in rotations:
                        raise ValueError(f"Unsupported video rotation: {rotation} degrees")
                    image = image.transpose(rotations[rotation])
                name = f"frame_{index}.jpg"
                image.save(output / name, quality=92, subsampling=0)
                yield {
                    "image": name, "video_pts_ns": relative_ns,
                    "timestamp_ns": epoch, "timestamp_source": source,
                }
            if start is None:
                raise ValueError("No video frames in the presentation interval")
    except (av.FFmpegError, KeyError, struct.error, ValueError) as error:
        raise ValueError(f"{video}: {error}") from error
