# Generated from image2gps commit 9f9879acdfd1ed941310ec1618dd7ef7bc3e2c2e.
# Regenerate from the matching training checkout; do not edit generated code.
from __future__ import annotations

import csv
from pathlib import Path
from PIL import Image, ImageOps
import torch
from torchvision import transforms
from torchvision.models import ResNet18_Weights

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


def _column(fieldnames, aliases):
    for name in aliases:
        if name in fieldnames:
            return name
    raise ValueError(f"Missing CSV column: expected one of {aliases}")


def prepare_data(csv_path: str):
    """Load every evaluation image in CSV order and return raw GPS labels."""
    csv_path = Path(csv_path)
    if csv_path.is_dir():
        csv_path = csv_path / "metadata.csv"

    transform = ImageTransform(augment=False)
    images, targets = [], []
    with csv_path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        columns = reader.fieldnames or []
        image_col = _column(columns, ("image_path", "filepath", "image", "path", "file_name"))
        lat_col = _column(columns, ("Latitude", "latitude", "lat"))
        lon_col = _column(columns, ("Longitude", "longitude", "lon"))
        for row in reader:
            path = csv_path.parent / Path(row[image_col])
            with Image.open(path) as photo:
                images.append(transform(ImageOps.exif_transpose(photo).convert("RGB")))
            # The evaluator's test CSV provides zeros. Targets never enter the image pipeline.
            targets.append([float(row[lat_col]), float(row[lon_col])])
    if not images:
        raise ValueError(f"No rows in {csv_path}")
    return torch.stack(images), torch.tensor(targets, dtype=torch.float64)
