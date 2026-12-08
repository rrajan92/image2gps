"""Bundle a partially fine-tuned DINOv2 checkpoint and its rebuilt retrieval gallery."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import torch

from image2gps.data import GPSFrame, distance_m, read_manifest, split_training
from image2gps.train import make_loader, write_predictions
from scripts.evaluate_dinov2_partial_retrieval import retrieval_layer
from scripts.run_heading_retrieval import add_retrieval_arguments, cell, error_summary, summarize
from scripts.run_retrieval_positions import read_predictions
from submission.export_submission import export, import_file
from submission.verify_submission import verify


def actual_predictions(model, loader, samples, frame, support, split):
    positions, weights, yaw = [], [], []
    with torch.inference_mode():
        for batch in loader:
            encoded = model.encode(batch["image"])
            heads = model.predict_embeddings(encoded)
            prediction, retrieval_weight = model.retrieval(encoded, heads)
            positions.append(prediction)
            weights.extend(retrieval_weight.tolist())
            headings = heads["heading"]
            yaw.extend(torch.atan2(headings[:, 0], headings[:, 1]).rad2deg().tolist())
    rows, summary = summarize("deployment", split, samples, torch.cat(positions), frame, support, [])
    for sample, row, weight, angle in zip(samples, rows, weights, yaw, strict=True):
        row["retrieval_weight"] = weight
        if sample.heading is not None:
            observed = torch.atan2(*torch.tensor(sample.heading, dtype=torch.float64)).rad2deg().item() % 360
            row["heading_deg"] = observed
            row["predicted_heading_deg"] = angle % 360
            row["heading_error_deg"] = abs((angle - observed + 180) % 360 - 180)
    return rows, next(row for row in summary if row["group"] == "all")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_retrieval_arguments(parser)
    parser.add_argument("--deployment-run", type=Path, required=True, help="incumbent gate configuration")
    parser.add_argument("--refreshed-run", type=Path, required=True, help="fine-tuned features and evaluation predictions")
    parser.add_argument("--metadata", type=Path, default=Path("data/test/metadata.csv"))
    parser.set_defaults(workers=0)
    args = parser.parse_args()
    if args.output.exists() or args.batch_size < 1 or args.workers < 0:
        parser.error("Use a new output directory and valid batch size and worker count")
    torch.set_num_threads(4)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    blocks = checkpoint["model_info"]["fine_tuned_last_blocks"]
    if blocks < 1:
        raise ValueError("Expected the fine-tuned checkpoint with its rebuilt features")
    frame = GPSFrame(**checkpoint["gps_frame"])
    settings = json.loads((args.deployment_run / "metrics.json").read_text(encoding="utf-8"))["deployment_gate"]
    train, val = split_training(read_manifest(args.data_dir / "train.csv", require_heading=True), 0.2, 5, args.seed)
    if [sample.name for sample in val] != checkpoint["validation_images"]:
        raise ValueError("Validation split does not match the checkpoint")
    test = read_manifest(args.data_dir / "test.csv", require_heading=False)
    features = torch.load(args.refreshed_run / "features" / "training.pt", map_location="cpu", weights_only=True)
    if features.shape != (len(train), 22 * settings["hidden_size"]) or not torch.isfinite(features).all():
        raise ValueError("Fine-tuned training gallery has unexpected dimensions or invalid features")
    retrieval = retrieval_layer(settings, train, features, frame, args)
    checkpoint["retrieval"] = settings
    checkpoint["model"].update({f"retrieval.{name}": value for name, value in retrieval.state_dict().items()})
    del features, retrieval
    support = Counter(cell(frame.encode(sample.gps), 20 / frame.scale_m) for sample in train)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temporary:
        work = Path(temporary)
        staging = work / "submission"
        staging.mkdir()
        inference = work / "inference.pt"
        torch.save(checkpoint, inference)
        del checkpoint
        bundle = staging / "bundle"
        export(inference, bundle)
        names = ("model.py", "preprocess.py", "model.pt")
        archive_path = staging / "submission.zip"
        with ZipFile(archive_path, "w", compression=ZIP_DEFLATED) as archive:
            for name in names:
                archive.write(bundle / name, name)
        with ZipFile(archive_path) as archive:
            if tuple(archive.namelist()) != names or archive.testzip() is not None:
                raise ValueError("Submission archive failed integrity verification")
            extracted = work / "verify"
            archive.extractall(extracted)
        # Verify the extracted archive against the upstream model on the original course CSV.
        verify(inference, extracted, args.metadata)
        module = import_file(extracted / "model.py", "_partial_finetune_submission")
        model = module.get_model()
        model.load_state_dict(torch.load(extracted / "model.pt", map_location="cpu", weights_only=True), strict=True)
        report = {"deployment_gate": settings, "source_checkpoint": str(args.checkpoint),
                  "source_gallery": str(args.refreshed_run / "features" / "training.pt"), "unfrozen_blocks": blocks}
        for split, samples in (("validation", val), ("test", test)):
            loader = make_loader(samples, frame, args, torch.device("cpu"))
            rows, metrics = actual_predictions(model, loader, samples, frame, support, split)
            expected = read_predictions(args.refreshed_run / f"{split}_unfreeze-{blocks}.csv", samples)
            differences = [distance_m((row["predicted_latitude"], row["predicted_longitude"]),
                                      (float(old["predicted_latitude"]), float(old["predicted_longitude"])))
                           for row, old in zip(rows, expected, strict=True)]
            report[split] = {**metrics, "cached_query_difference_m": error_summary(differences)}
            write_predictions(staging / f"{split}_predictions.csv", rows)
            print(split, " / ".join(f"{metrics[key]:.2f}" for key in ("mean", "p50", "p90")),
                  f"CPU export vs. cached query mean difference {fmean(differences):.3f} m", flush=True)
        (staging / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        staging.rename(args.output)
    print(f"Verified submission and predictions in {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
