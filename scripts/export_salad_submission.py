"""Build and verify the SALAD-shortlist dual-reranker course submission."""

import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZIP_DEFLATED, ZipFile

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from image2gps.data import GPSFrame, ImageGPSDataset, distance_m, read_manifest, split_training
from image2gps.train import write_predictions
from scripts.cache_salad_features import load_salad
from scripts.run_dinov2_partial_finetune import heading_errors_deg
from scripts.run_heading_retrieval import build_prototypes, error_summary, image_anchor_ids
from scripts.run_salad_retrieval import load_salad_features
from submission.export_submission import import_file


ADAPTER = Path(__file__).resolve().parents[1] / "submission" / "salad_adapter.py"
VARIANT = "salad-shortlist-combined-rerank"
FILES = ("model.py", "preprocess.py", "model.pt")


@torch.no_grad()
def native_backbone_state(backbone):
    source = backbone.state_dict()
    state = {
        "embeddings.cls_token": source["cls_token"],
        "embeddings.mask_token": source["mask_token"],
        # Preserve Facebook's historical interpolation at the fixed evaluation resolution.
        "embeddings.position_embeddings": backbone.interpolate_pos_encoding(torch.zeros(1, 257, 768), 224, 224),
    }
    for field in ("weight", "bias"):
        state[f"embeddings.patch_embeddings.projection.{field}"] = source[f"patch_embed.proj.{field}"]
        state[f"layernorm.{field}"] = source[f"norm.{field}"]
    for index in range(len(backbone.blocks)):
        upstream, native = f"blocks.{index}.", f"encoder.layer.{index}."
        for part in ("norm1", "norm2", "mlp.fc1", "mlp.fc2"):
            for field in ("weight", "bias"):
                state[f"{native}{part}.{field}"] = source[f"{upstream}{part}.{field}"]
        for field in ("weight", "bias"):
            qkv = source[f"{upstream}attn.qkv.{field}"].chunk(3, dim=0)
            for projection, tensor in zip(("query", "key", "value"), qkv):
                state[f"{native}attention.attention.{projection}.{field}"] = tensor.contiguous().clone()
            state[f"{native}attention.output.dense.{field}"] = source[f"{upstream}attn.proj.{field}"]
        for layer in (1, 2):
            state[f"{native}layer_scale{layer}.lambda1"] = source[f"{upstream}ls{layer}.gamma"]
    return state


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def build(args, folder, train, frame):
    metadata = json.loads((args.salad_run / "features.json").read_text())
    if digest(args.salad_weights) != metadata["identity"]["weights_sha256"]:
        raise ValueError("The SALAD weights differ from those used to cache features")
    features = load_salad_features(metadata["splits"]["training"], train)
    incumbent = args.incumbent_run / "bundle"
    state = torch.load(incumbent / "model.pt", map_location="cpu", weights_only=True)
    raw = features["descriptor"]
    ids, locations, prototypes, headings = build_prototypes(train, F.normalize(raw.float(), dim=1), frame, 10, 8)
    expected = {
        "anchor_ids": ids, "locations": locations, "reference_headings": headings,
        "image_anchor_ids": image_anchor_ids(train, frame, 10, 8),
        "image_headings": torch.tensor([sample.heading for sample in train]),
    }
    for key, value in expected.items():
        torch.testing.assert_close(state[f"retrieval.{key}"], value, atol=0, rtol=0)
    head = torch.load(args.salad_head, map_location="cpu", weights_only=True)
    if Path(head["feature_source"]).resolve() != args.salad_run.resolve():
        raise ValueError("The SALAD heading head was trained with a different feature cache")
    backbone, aggregator = load_salad(args)
    state.update({f"salad_backbone.{key}": value for key, value in native_backbone_state(backbone).items()})
    state.update({f"salad_aggregation.{key}": value for key, value in aggregator.state_dict().items()})
    state.update({f"salad_heading.{key}": value for key, value in head["head"].items()
                  if key.partition(".")[0] in {"shared", "strips", "heading"}})
    state.update(salad_prototypes=prototypes, salad_descriptors=raw, salad_patches=features["patches"])
    folder.mkdir()
    (folder / "model.py").write_text(
        (incumbent / "model.py").read_text(encoding="utf-8") + "\n\n" + ADAPTER.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    shutil.copyfile(incumbent / "preprocess.py", folder / "preprocess.py")
    torch.save(state, folder / "model.pt")
    return backbone, aggregator


@torch.inference_mode()
def verify_encoder(model, backbone, aggregator, pictures):
    tokens = backbone.forward_features(pictures)
    native = model.salad_backbone(pixel_values=pictures).last_hidden_state
    torch.testing.assert_close(native[:, 0], tokens["x_norm_clstoken"], atol=0.001, rtol=0.001)
    torch.testing.assert_close(native[:, 1:], tokens["x_norm_patchtokens"], atol=0.001, rtol=0.001)
    patches = tokens["x_norm_patchtokens"].reshape(-1, 16, 16, 768).permute(0, 3, 1, 2).contiguous()
    cls = tokens["x_norm_clstoken"]
    official = aggregator((patches, cls))
    torch.testing.assert_close(model.salad_aggregation(patches, cls), official, atol=1e-6, rtol=1e-5)
    print("Native CPU SALAD agrees with official ViT-B/14 tokens and pooling", flush=True)


def verify_course_api(model, preprocess, metadata, folder, samples):
    images, targets = preprocess.prepare_data(str(metadata))
    lookup = {sample.image.name: sample for sample in samples}
    if len(lookup) != len(samples):
        raise ValueError("The course test filenames must be unique")
    with metadata.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
        fieldnames = reader.fieldnames
    for row, target in zip(rows, targets.tolist()):
        address = (metadata.parent / row["file_name"]).resolve()
        sample = lookup[address.name]
        if list(sample.gps) != target or digest(sample.image) != digest(address):
            raise ValueError(f"Course and processed test data differ for {address.name}")
        row.update(file_name=str(address), Latitude=0, Longitude=0)
    hidden = folder / "hidden_test.csv"
    with hidden.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    pictures, zeros = preprocess.prepare_data(str(hidden))
    torch.testing.assert_close(pictures, images, atol=0, rtol=0)
    assert not zeros.any(), "Zero-label test metadata did not load correctly"
    reference = model.predict(pictures)
    for count in (1, 4):
        predictions = [gps for batch in images.split(count) for gps in model.predict(list(batch))]
        assert max(map(distance_m, reference, predictions)) < 0.05, "Prediction varies with batch size"
    hidden.unlink()
    print(f"Course API reproduced {len(pictures)} predictions with hidden labels and batch sizes 1, 4 and 10", flush=True)
    return pictures


def evaluate(output, split, model, samples, args):
    frame = model.gps_frame
    loader = DataLoader(ImageGPSDataset(samples, frame), batch_size=args.batch_size, num_workers=0)
    cached_path = args.comparison_run / f"{split}_{VARIANT}.csv"
    with cached_path.open(encoding="utf-8", newline="") as handle:
        prior = {row["image"]: (float(row["predicted_latitude"]), float(row["predicted_longitude"]))
                 for row in csv.DictReader(handle)}
    rows, differences, yaw_errors, salad_yaw_errors = [], [], [], []
    started = monotonic()
    for batch in loader:
        positions, blend, heading, salad_heading = model.predict_details(batch["image"])
        if "heading" in batch:
            yaw_errors.extend(heading_errors_deg(heading, batch["heading"]).tolist())
            salad_yaw_errors.extend(heading_errors_deg(salad_heading, batch["heading"]).tolist())
        for name, xy, truth, gate in zip(batch["name"], positions.tolist(), batch["gps"].tolist(), blend.tolist()):
            gps = frame.decode(xy)
            differences.append(distance_m(gps, prior[name]))
            rows.append({"image": name, "predicted_latitude": gps[0], "predicted_longitude": gps[1],
                         "latitude": truth[0], "longitude": truth[1], "error_m": distance_m(gps, truth),
                         "retrieval_weight": gate})
        if len(rows) % 128 == 0 or len(rows) == len(samples):
            print(f"CPU {split}: {len(rows)}/{len(samples)} images in {monotonic() - started:.0f}s", flush=True)
    result = error_summary([row["error_m"] for row in rows])
    result["cached_prediction_difference_m"] = {**error_summary(differences), "max": max(differences)}
    if result["cached_prediction_difference_m"]["mean"] > 0.25:
        raise ValueError(f"CPU {split} predictions differ from the cached experiment: {result}")
    if yaw_errors:
        result["incumbent_heading_error_deg"] = error_summary(yaw_errors)
        result["salad_heading_error_deg"] = error_summary(salad_yaw_errors)
    write_predictions(output / f"{split}_predictions.csv", rows)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("incumbent-run", "salad-run", "salad-head", "salad-weights", "salad-source",
                 "dinov2-source", "comparison-run", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed-session-holdout"))
    parser.add_argument("--test-metadata", type=Path, default=Path("data/test/metadata.csv"))
    parser.add_argument("--batch-size", type=int, choices=(8, 16, 32), default=16)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    incumbent_metrics = json.loads((args.incumbent_run / "metrics.json").read_text())
    checkpoint = torch.load(incumbent_metrics["source_checkpoint"], map_location="cpu", weights_only=True)
    frame = GPSFrame(**checkpoint["gps_frame"])
    train, validation = split_training(read_manifest(args.data_dir / "train.csv", require_heading=True), 0.2, 5, 5190)
    if [sample.name for sample in validation] != checkpoint["validation_images"]:
        raise ValueError("Validation split differs from the 26.6 m run")
    test = read_manifest(args.data_dir / "test.csv", require_heading=False)
    print(f"Packaging dual reranker with the original {len(train)}-image reference gallery", flush=True)
    with TemporaryDirectory(prefix=".salad-export-", dir=args.output.parent) as directory:
        root = Path(directory)
        output = root / "verified"
        output.mkdir()
        bundle = root / "bundle"
        backbone, aggregator = build(args, bundle, train, frame)
        archive = output / "submission.zip"
        with ZipFile(archive, "w", compression=ZIP_DEFLATED, compresslevel=1) as destination:
            for name in FILES:
                destination.write(bundle / name, name)
        shutil.rmtree(bundle)
        extracted = root / "extracted"
        with ZipFile(archive) as source:
            if tuple(source.namelist()) != FILES:
                raise ValueError("Unexpected file layout in the submission")
            source.extractall(extracted)
        model = import_file(extracted / "model.py", "_salad_submission_model").get_model()
        model.load_state_dict(torch.load(extracted / "model.pt", map_location="cpu", weights_only=True), strict=True)
        preprocess = import_file(extracted / "preprocess.py", "_salad_submission_preprocess")
        examples, _ = preprocess.prepare_data(str(args.test_metadata))
        verify_encoder(model, backbone, aggregator, examples[:2])
        del backbone, aggregator, examples
        verify_course_api(model, preprocess, args.test_metadata, root, test)
        metrics = {"variant": VARIANT, "archive_bytes": archive.stat().st_size, "archive_sha256": digest(archive),
                   "incumbent_run": str(args.incumbent_run), "salad_run": str(args.salad_run)}
        for split, samples in (("test", test), ("validation", validation)):
            metrics[split] = evaluate(output, split, model, samples, args)
            print(split, json.dumps(metrics[split]), flush=True)
        (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        output.rename(args.output)
    print(f"Verified archive saved to {args.output / 'submission.zip'}", flush=True)


if __name__ == "__main__":
    main()
