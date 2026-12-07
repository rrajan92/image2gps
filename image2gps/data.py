"""Manifest datasets, image preprocessing, and local GPS coordinates."""

import csv
from dataclasses import dataclass
import math
from pathlib import Path
import random

from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.models import ResNet18_Weights


EARTH_RADIUS_M = 6_371_008.8


@dataclass(frozen=True)
class Sample:
    image: Path
    name: str
    gps: tuple[float, float]
    heading: tuple[float, float] | None = None
    recording: str = ""
    timestamp_ns: int = 0
    split_group: str = ""
    train_only: bool = False
    split: str = ""
    is_video_frame: bool = False


def read_manifest(path: Path, *, require_heading: bool, image_root: Path | None = None) -> list[Sample]:
    image_root = path.parent if image_root is None else image_root
    samples = []
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {"image", "latitude", "longitude"}
        if require_heading:
            required.update(("heading_sin", "heading_cos", "recording", "timestamp_ns"))
        if missing := required.difference(reader.fieldnames or ()):
            raise ValueError(f"{path}: missing columns {', '.join(sorted(missing))}")
        for row in reader:
            try:
                if require_heading:
                    is_valid = (row.get("is_valid") or "").strip().lower()
                    if is_valid not in ("", "true", "false"):
                        raise ValueError("is_valid must be true or false")
                    if is_valid == "false":
                        continue
                name = row["image"]
                relative = Path(name)
                if relative.is_absolute() or ".." in relative.parts or not relative.parts:
                    raise ValueError(f"invalid relative image path {name!r}")
                gps = float(row["latitude"]), float(row["longitude"])
                if not (-90 <= gps[0] <= 90 and -180 <= gps[1] <= 180):
                    raise ValueError("invalid latitude or longitude")
                if require_heading:
                    sine, cosine = float(row["heading_sin"]), float(row["heading_cos"])
                    norm = math.hypot(sine, cosine)
                    recording, timestamp = row["recording"], int(row["timestamp_ns"])
                    if not math.isfinite(norm) or norm < 1e-6 or not recording or timestamp <= 0:
                        raise ValueError("invalid heading, recording ID, or timestamp")
                    train_only = (row.get("train_only") or "").strip().lower()
                    if train_only not in ("", "true", "false"):
                        raise ValueError("train_only must be true or false")
                    split = (row.get("split") or "").strip().lower()
                    if split not in ("", "train", "validation"):
                        raise ValueError("split must be train or validation")
                    if train_only == "true" and split == "validation":
                        raise ValueError("train-only samples cannot be assigned to validation")
                    samples.append(Sample(
                        image_root / relative, name, gps, (sine / norm, cosine / norm),
                        recording, timestamp, row.get("split_group") or recording,
                        train_only=train_only == "true",
                        split=split,
                        is_video_frame=bool((row.get("video_pts_ns") or "").strip()),
                    ))
                else:
                    samples.append(Sample(image_root / relative, name, gps))
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path}:{reader.line_num}: {error}") from error
    if not samples:
        raise ValueError(f"{path}: manifest is empty")
    if len({sample.image for sample in samples}) != len(samples):
        raise ValueError(f"{path}: duplicate image paths")
    return samples


def split_training(samples: list[Sample], fraction: float, gap_seconds: float, seed: int):
    if any(sample.split for sample in samples):
        training = [sample for sample in samples if sample.split == "train"]
        validation = [sample for sample in samples if sample.split == "validation"]
        if len(training) + len(validation) != len(samples):
            raise ValueError("A fixed split requires a split assignment for every usable sample.")
        if not training or not validation:
            raise ValueError("A fixed split requires both training and validation samples.")
        return training, validation

    groups = {}
    for sample in samples:
        groups.setdefault(sample.split_group or sample.recording, []).append(sample)
    train_only_groups = {
        key for key, group in groups.items() if any(sample.train_only for sample in group)
    }
    group_ids = sorted(groups.keys() - train_only_groups)
    if not group_ids:
        raise ValueError("No validation candidates remain after applying the train-only groups.")
    if len(group_ids) > 1:
        random.Random(seed).shuffle(group_ids)
        count = min(len(group_ids) - 1, math.ceil(len(group_ids) * fraction))
        validation = [sample for key in group_ids[:count] for sample in groups[key]]
        training = [sample for key in group_ids[count:] for sample in groups[key]]
    else:
        ordered = sorted(groups[group_ids[0]], key=lambda sample: sample.timestamp_ns)
        count = math.ceil(len(ordered) * fraction)
        validation = ordered[-count:]
        cutoff = validation[0].timestamp_ns - round(gap_seconds * 1_000_000_000)
        training = [sample for sample in ordered[:-count] if sample.timestamp_ns < cutoff]
    training.extend(sample for sample in samples if (sample.split_group or sample.recording) in train_only_groups)
    if not training or not validation:
        raise ValueError("The validation split leaves no training samples. Reduce the validation gap or fraction.")
    return training, validation


def wrap_longitude(degrees: float) -> float:
    return (degrees + 180) % 360 - 180


@dataclass(frozen=True)
class GPSFrame:
    latitude: float
    longitude: float
    scale_m: float

    @classmethod
    def fit(cls, training: list[Sample]):
        latitude = math.fsum(sample.gps[0] for sample in training) / len(training)
        angles = [math.radians(sample.gps[1]) for sample in training]
        longitude = math.degrees(math.atan2(
            math.fsum(map(math.sin, angles)), math.fsum(map(math.cos, angles))
        ))
        if abs(latitude) > 89.9:
            raise ValueError("The local GPS projection requires a training origin away from the poles")
        origin = cls(latitude, longitude, 1.0)
        squared_m = math.fsum(
            east * east + north * north for east, north in (origin.encode(s.gps) for s in training)
        )
        return cls(latitude, longitude, max(1.0, math.sqrt(squared_m / (2 * len(training)))))

    def encode(self, gps: tuple[float, float]) -> tuple[float, float]:
        latitude, longitude = gps
        north = EARTH_RADIUS_M * math.radians(latitude - self.latitude)
        east = EARTH_RADIUS_M * math.radians(wrap_longitude(longitude - self.longitude))
        east *= math.cos(math.radians(self.latitude))
        return east / self.scale_m, north / self.scale_m

    def decode(self, position: tuple[float, float]) -> tuple[float, float]:
        east, north = position
        latitude = self.latitude + math.degrees(north * self.scale_m / EARTH_RADIUS_M)
        east_radius = EARTH_RADIUS_M * math.cos(math.radians(self.latitude))
        longitude = self.longitude + math.degrees(east * self.scale_m / east_radius)
        return max(-90.0, min(90.0, latitude)), wrap_longitude(longitude)


def distance_m(gps_a: tuple[float, float], gps_b: tuple[float, float]) -> float:
    lat_a, lon_a = gps_a
    lat_b, lon_b = gps_b
    lat_delta = math.radians(lat_b - lat_a)
    lon_delta = math.radians(wrap_longitude(lon_b - lon_a))
    haversine = math.sin(lat_delta / 2) ** 2 + (
        math.cos(math.radians(lat_a)) * math.cos(math.radians(lat_b)) * math.sin(lon_delta / 2) ** 2
    )
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(min(1.0, max(0.0, haversine))))


class ImageTransform:
    def __init__(self, *, augment: bool):
        config = ResNet18_Weights.DEFAULT.transforms()
        self.size = tuple(config.crop_size * 2)
        self.padding = tuple(round(channel * 255) for channel in config.mean)
        self.jitter = transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15) if augment else None
        self.to_tensor = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=config.mean, std=config.std),
        ])

    def __call__(self, image: Image.Image) -> torch.Tensor:
        if self.jitter is not None:
            image = self.jitter(image)
        image = ImageOps.pad(image, self.size, method=Image.Resampling.BILINEAR, color=self.padding)
        return self.to_tensor(image)


class ImageGPSDataset(Dataset):
    def __init__(self, samples: list[Sample], gps_frame: GPSFrame, *, augment: bool = False):
        self.samples = samples
        self.transform = ImageTransform(augment=augment)
        self.positions = torch.tensor([gps_frame.encode(s.gps) for s in samples], dtype=torch.float32)

    def __len__(self):
        return len(self.samples)

    def target(self, index):
        sample = self.samples[index]
        item = {
            "name": sample.name,
            "position": self.positions[index],
            "gps": torch.tensor(sample.gps, dtype=torch.float64),
        }
        if sample.heading is not None:
            item["heading"] = torch.tensor(sample.heading, dtype=torch.float32)
        return item

    def __getitem__(self, index):
        with Image.open(self.samples[index].image) as source:
            image = self.transform(ImageOps.exif_transpose(source).convert("RGB"))
        return {"image": image, **self.target(index)}
