"""Package a fitted heading retrieval gate and generate its deployment predictions."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import torch
from torch.nn import functional as F

from image2gps.retrieval import HeadingRetrieval, descriptor
from image2gps.train import write_predictions
from scripts.run_heading_retrieval import (
    add_retrieval_arguments, build_prototypes, cached_clean_views, cell, image_anchor_ids,
    load_retrieval_data, summarize,
)
from scripts.run_patch_reranking import patch_feature_model
from submission.export_submission import export
from submission.verify_submission import verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_retrieval_arguments(parser)
    parser.add_argument("--gate-run", type=Path, required=True)
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--image-shortlist-against", type=Path,
                          help="prior prototype deployment whose retrieval settings the image shortlist uses")
    variants.add_argument("--patch-against", type=Path, help="prior prototype deployment for patch reranking")
    parser.add_argument("--patch-weight", type=float, default=1.6)
    parser.add_argument("--metadata", type=Path, default=Path("data/test/metadata.csv"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new directory")
    if args.batch_size < 1 or args.workers < 0 or min(args.anchor_width_m, args.heading_bins,
                                                     args.candidates, args.temperature) <= 0:
        parser.error("invalid cache or retrieval parameters")

    if args.patch_against is not None:
        previous = json.loads((args.patch_against / "metrics.json").read_text(encoding="utf-8"))["deployment_gate"]
        if previous.get("images") or not math.isfinite(args.patch_weight) or args.patch_weight <= 0:
            parser.error("patch reranking needs the prototype deployment and a positive weight")
        fit = previous
        args.candidates = previous["candidates"]
        args.temperature = previous["temperature"]
        heading_weight = previous["heading_weight"]
        expected = args.gate_run / f"patch-{args.patch_weight:g}/test_predictions.csv"
    elif args.image_shortlist_against is None:
        audit = json.loads((args.gate_run / "gate_diagnostics.json").read_text(encoding="utf-8"))
        fit = audit["calibration"]["reranked"]["local_test_fit"]
        heading_weight = audit["heading_weight"]
        expected = args.gate_run / "calibrated-reranked/test_predictions.csv"
    else:
        previous = json.loads((args.image_shortlist_against / "metrics.json").read_text(encoding="utf-8"))["deployment_gate"]
        audit = json.loads((args.gate_run / "shortlist_diagnostics.json").read_text(encoding="utf-8"))
        fit = audit["calibration"]["image-shortlist"]["local_test_fit"]
        args.candidates = previous["candidates"]
        args.temperature = previous["temperature"]
        heading_weight = previous["heading_weight"]
        expected = args.gate_run / "cross-session/image-shortlist/test_predictions.csv"
    model, frame, training, validation, test, features = load_retrieval_data(args)
    references = descriptor(features, model.hidden_size)
    anchor_ids, locations, prototypes, reference_headings = build_prototypes(
        training, references, frame, args.anchor_width_m, args.heading_bins,
    )
    support = Counter(cell(frame.encode(sample.gps), 20 / frame.scale_m) for sample in training)
    config = {
        "anchors": len(locations), "prototypes": len(prototypes), "hidden_size": model.hidden_size,
        "scale_m": frame.scale_m, "candidates": args.candidates, "temperature": args.temperature,
        "heading_weight": heading_weight, "radius_m": fit["radius_m"], "max_weight": fit["max_weight"],
    }
    state = {
        "anchor_ids": anchor_ids, "locations": locations, "prototypes": prototypes,
        "reference_headings": reference_headings,
    }
    if args.image_shortlist_against is not None or args.patch_against is not None:
        config["images"] = len(references)
        state["image_anchor_ids"] = image_anchor_ids(training, frame, args.anchor_width_m, args.heading_bins)
        state["image_descriptors"] = references
    if args.patch_against is not None:
        model = patch_feature_model(model)
        spatial = cached_clean_views(model, training, frame, args, "training")
        if not torch.equal(spatial[:, :model.spatial_base_width], features):
            raise ValueError("The spatial and pooled training caches do not match")
        config["patch_weight"] = args.patch_weight
        state["image_headings"] = torch.tensor([sample.heading for sample in training], dtype=features.dtype)
        state["image_patches"] = F.normalize(spatial[:, model.spatial_base_width:].reshape(-1, 16, model.hidden_size), dim=2)
        del spatial
    retrieval = HeadingRetrieval(**config)
    retrieval.load_state_dict(state, strict=True)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    checkpoint["retrieval"] = config
    checkpoint["model"].update({f"retrieval.{name}": value for name, value in retrieval.state_dict().items()})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as tmp:
        work = Path(tmp)
        deployment = work / "deployment"
        deployment.mkdir()
        export_checkpoint = work / "inference.pt"
        torch.save(checkpoint, export_checkpoint)
        bundle = deployment / "bundle"
        export(export_checkpoint, bundle)
        names = ("model.py", "preprocess.py", "model.pt")
        archive_path = deployment / "submission.zip"
        with ZipFile(archive_path, "w", compression=ZIP_DEFLATED) as archive:
            for name in names:
                archive.write(bundle / name, name)
        with ZipFile(archive_path) as archive:
            if tuple(archive.namelist()) != names or archive.testzip() is not None:
                raise ValueError("Submission archive failed integrity verification")
            extracted = work / "verify"
            archive.extractall(extracted)
        verify(export_checkpoint, extracted, args.metadata, expected)

        summary = {}
        with torch.inference_mode():
            for split, samples in (("validation", validation), ("test", test)):
                features = cached_clean_views(model, samples, frame, args, split)
                outputs = [retrieval(batch, model.predict_embeddings(batch)) for batch in features.split(args.batch_size)]
                positions = torch.cat([result[0] for result in outputs])
                rows, metrics = summarize("deployment", split, samples, positions, frame, support, [])
                for row, weight in zip(rows, torch.cat([result[1] for result in outputs]).tolist()):
                    row["retrieval_weight"] = weight
                write_predictions(deployment / f"{split}_predictions.csv", rows)
                summary[split] = next(row for row in metrics if row["group"] == "all")
        (deployment / "metrics.json").write_text(
            json.dumps({"deployment_gate": config, "validation_used_for_gate_fit": True, **summary}, indent=2) + "\n",
            encoding="utf-8",
        )
        deployment.rename(args.output)
    print(f"Verified submission and predictions in {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
