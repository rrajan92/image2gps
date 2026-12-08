"""Compare an exported bundle against the upstream checkpoint on labeled local photos."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from PIL import Image, ImageOps
import torch

from image2gps.data import GPSFrame, ImageTransform, distance_m
from image2gps.model import ImageGPSModel, make_dinov2_model
from image2gps.retrieval import HeadingRetrieval
from submission.export_submission import import_file


def reference_model(checkpoint):
    info = checkpoint["model_info"]
    if info["backbone"] == "dinov2-small":
        model = make_dinov2_model(
            config=info["backbone_config"],
            pooling=info.get("dino_pooling", "quadrants"),
            contiguous_pooling=info.get("contiguous_pooling", False),
            shared_residual=info.get("shared_residual", False),
            gps_correction=info.get("gps_correction", "none"),
            zone_grid=info.get("zone_grid"),
            zone_refiner_widths=info.get("zone_refiner_widths", (128,)),
            heading_gem=info.get("heading_gem", False),
            spatial_attention=info.get("spatial_attention", "none"),
            patch_features=bool(checkpoint.get("retrieval", {}).get("patch_weight")),
        )
    elif info["backbone"] == "resnet18":
        model = ImageGPSModel(pretrained=False)
    else:
        raise ValueError(f"Unsupported reference backbone: {info['backbone']}")
    if "retrieval" in checkpoint:
        model.retrieval = HeadingRetrieval(**checkpoint["retrieval"])
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.eval()


def verify(checkpoint_path, bundle, csv_path, expected_path=None):
    model_module = import_file(bundle / "model.py", "_verify_model")
    preprocess = import_file(bundle / "preprocess.py", "_verify_preprocess")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    weights = torch.load(bundle / "model.pt", map_location="cpu", weights_only=True)

    original = reference_model(checkpoint)
    model = model_module.get_model()
    model.load_state_dict(weights, strict=True)
    model.eval()
    gps = GPSFrame(**checkpoint["gps_frame"])

    images, labels = preprocess.prepare_data(str(csv_path))
    assert images.shape == (len(labels), 3, 224, 224)
    assert torch.isfinite(images).all()
    with csv_path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        cols = reader.fieldnames or []
        path_col = next(c for c in ("image_path", "filepath", "image", "path", "file_name") if c in cols)
        lat_col = next(c for c in ("Latitude", "latitude", "lat") if c in cols)
        lon_col = next(c for c in ("Longitude", "longitude", "lon") if c in cols)
        rows = list(reader)
    assert len(rows) == len(images)
    transform = ImageTransform(augment=False)
    reference_images, reference_labels = [], []
    for row in rows:
        with Image.open(csv_path.parent / row[path_col]) as photo:
            reference_images.append(transform(ImageOps.exif_transpose(photo).convert("RGB")))
        reference_labels.append([float(row[lat_col]), float(row[lon_col])])
    assert torch.equal(images, torch.stack(reference_images)), "Preprocessing differs."
    assert torch.equal(labels, torch.tensor(reference_labels, dtype=torch.float64))
    print(f"Preprocessing: exact tensor match on {len(images)} images.")

    # Simulate the hidden-label CSV contract without changing the sample data.
    with TemporaryDirectory() as directory:
        masked = Path(directory) / "metadata.csv"
        with masked.open("w", encoding="utf-8", newline="") as destination:
            writer = csv.DictWriter(destination, fieldnames=cols)
            writer.writeheader()
            for row in rows:
                writer.writerow({
                    **row,
                    path_col: str((csv_path.parent / row[path_col]).resolve()),
                    lat_col: "0", lon_col: "0",
                })
        masked_images, masked_labels = preprocess.prepare_data(str(masked))
        assert torch.equal(images, masked_images) and not masked_labels.any()
    print("Hidden-label simulation: identical inputs when all GPS labels are zero.")

    with torch.inference_mode():
        reference = []
        for batch in images.split(4):
            if getattr(original, "retrieval", None) is None:
                outputs = original(batch, include_heading=False)["position"]
            else:
                embeddings = original.encode(batch)
                outputs, _ = original.retrieval(embeddings, original.predict_embeddings(embeddings))
            reference.extend(gps.decode(x) for x in outputs.tolist())

    start = time.perf_counter()
    predicted = []
    for batch in images.split(4):
        predicted.extend(model.predict(list(batch)))
    elapsed = time.perf_counter() - start
    assert len(predicted) == len(reference_labels)
    assert all(len(pair) == 2 and all(math.isfinite(v) for v in pair) for pair in predicted)

    # Compare the actual distance between predictions, not just mean error.
    differences = [distance_m(a, b) for a, b in zip(reference, predicted)]
    max_diff = max(differences)
    assert max_diff < 0.05, f"Upstream prediction mismatch: {max_diff:.6f} m"
    for batch_size in (1, 32):
        other = [gps_pair for batch in images.split(batch_size) for gps_pair in model.predict(batch)]
        assert len(other) == len(predicted)
        assert max(distance_m(a, b) for a, b in zip(predicted, other)) < 0.05
    print(f"Model: max distance from original CPU predictions = {max_diff:.6f} m.")
    print("Batch sizes 1, 4 and 32: equivalent predictions.")

    reference_mean = math.fsum(distance_m(a, b) for a, b in zip(reference, reference_labels)) / len(reference)
    exported_mean = math.fsum(distance_m(a, b) for a, b in zip(predicted, reference_labels)) / len(predicted)
    print(f"Original CPU mean error: {reference_mean:.6f} m")
    print(f"Exported CPU mean error: {exported_mean:.6f} m")
    print(f"Exported CPU inference: {elapsed:.3f} s ({1000 * elapsed / len(images):.1f} ms/image)")

    if expected_path:
        with expected_path.open(encoding="utf-8-sig", newline="") as source:
            expected = list(csv.DictReader(source))
        if len(expected) != len(rows):
            raise ValueError("Expected predictions must contain the same rows in the same order.")
        for row, expected_row in zip(rows, expected):
            assert Path(row[path_col]).name == Path(expected_row["image"]).name
        saved = [(float(row["predicted_latitude"]), float(row["predicted_longitude"])) for row in expected]
        saved_differences = [distance_m(a, b) for a, b in zip(saved, predicted)]
        saved_max = max(saved_differences)
        saved_mean = math.fsum(float(row["error_m"]) for row in expected) / len(expected)
        print(f"Saved reference mean error: {saved_mean:.6f} m")
        print(f"Maximum distance from saved reference predictions: {saved_max:.6f} m")
        assert saved_max < 0.25, "Saved prediction mismatch: check source revision and image data."

    print("PASS: all compatibility checks.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--expected", type=Path)
    args = parser.parse_args()
    verify(args.checkpoint, args.bundle, args.csv, args.expected)


if __name__ == "__main__":
    main()
