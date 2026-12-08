"""Export the single-encoder, global-descriptor SALAD ablation as a CPU bundle."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import torch
from torch.utils.data import DataLoader

from image2gps.data import ImageGPSDataset, distance_m, read_manifest, split_training
from image2gps.train import write_predictions
from scripts.export_salad_submission import FILES, digest, verify_course_api
from scripts.run_heading_retrieval import error_summary
from scripts.run_retrieval_positions import read_predictions
from submission.export_submission import import_file, upstream_definitions


MODEL_ADAPTER = Path(__file__).resolve().parents[1] / "submission" / "salad_global_adapter.py"
DEFINITIONS = (
    "DinoEmbeddings", "DinoSelfAttention", "DinoAttention", "DinoLayerScale", "DinoMLP", "DinoBlock", "TorchDinov2",
    "GPS_FRAME", "EARTH_RADIUS_M", "wrap_longitude", "GPSFrame", "best_view_per_anchor", "weighted_position",
    "SALAD_CONFIG", "SaladAggregation",
)
VARIANT = "salad-pure-visual-only"


def build(folder, reference, config):
    source = (reference / "model.py").read_text(encoding="utf-8")
    parent_state = torch.load(reference / "model.pt", map_location="cpu", weights_only=True, mmap=True)
    state = {name.removeprefix("salad_"): value for name, value in parent_state.items()
             if name.startswith(("salad_backbone.", "salad_aggregation."))}
    state.update(
        prototypes=parent_state["salad_prototypes"],
        anchor_ids=parent_state["retrieval.anchor_ids"],
        locations=parent_state["retrieval.locations"],
    )
    parameters = {"PROTOTYPES": len(state["prototypes"]), "ANCHORS": len(state["locations"]),
                  "CANDIDATES": config["candidates"], "TEMPERATURE": config["temperature"]}
    parameters_source = "\n".join(f"{key} = {value!r}" for key, value in parameters.items())
    header = (
        "from __future__ import annotations\n\n"
        "from dataclasses import dataclass\nfrom types import SimpleNamespace\n"
        "import math\nimport torch\nfrom torch import nn\nfrom torch.nn import functional as F"
    )
    folder.mkdir()
    (folder / "model.py").write_text(
        "\n\n".join((header, upstream_definitions(source, DEFINITIONS), parameters_source,
                    MODEL_ADAPTER.read_text(encoding="utf-8"))),
        encoding="utf-8",
    )
    (folder / "preprocess.py").write_bytes((reference / "preprocess.py").read_bytes())
    torch.save(state, folder / "model.pt")
    return parameters


def evaluate(model, reference, samples, output, split):
    ordered = read_predictions(reference, samples)
    expected = [(float(row["predicted_latitude"]), float(row["predicted_longitude"])) for row in ordered]
    loader = DataLoader(ImageGPSDataset(samples, model.gps_frame), batch_size=16, num_workers=0)
    rows = []
    for batch in loader:
        prediction = model.predict(batch["image"])
        for name, gps, truth in zip(batch["name"], prediction, batch["gps"].tolist()):
            rows.append({"image": name, "predicted_latitude": gps[0], "predicted_longitude": gps[1],
                         "latitude": truth[0], "longitude": truth[1], "error_m": distance_m(gps, truth)})
        if len(rows) % 128 == 0 or len(rows) == len(samples):
            print(f"CPU {split}: {len(rows)}/{len(samples)} images", flush=True)
    differences = [distance_m((row["predicted_latitude"], row["predicted_longitude"]), prior)
                   for row, prior in zip(rows, expected)]
    metrics = error_summary([row["error_m"] for row in rows])
    metrics["cached_prediction_difference_m"] = {**error_summary(differences), "max": max(differences)}
    if metrics["cached_prediction_difference_m"]["mean"] > 0.025:
        raise ValueError(f"CPU {split} failed parity with the global-only experiment: {metrics}")
    write_predictions(output / f"{split}_predictions.csv", rows)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("source-run", "comparison-run", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed-session-holdout"))
    parser.add_argument("--test-metadata", type=Path, default=Path("data/test/metadata.csv"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    parent = json.loads((args.source_run / "metrics.json").read_text())
    incumbent = json.loads((Path(parent["incumbent_run"]) / "metrics.json").read_text())
    source_archive = args.source_run / "submission.zip"
    if digest(source_archive) != parent["archive_sha256"]:
        raise ValueError("The parent SALAD archive differs from the verified bundle")
    _, validation = split_training(read_manifest(args.data_dir / "train.csv", require_heading=True), 0.2, 5, 5190)
    test = read_manifest(args.data_dir / "test.csv", require_heading=False)

    with TemporaryDirectory(prefix=".salad-global-", dir=args.output.parent) as directory:
        staging = Path(directory)
        reference = staging / "reference"
        with ZipFile(source_archive) as source:
            for filename in FILES:
                source.extract(filename, reference)
        output = staging / "verified"
        output.mkdir()
        bundle = staging / "bundle"
        parameters = build(bundle, reference, incumbent["deployment_gate"])
        archive = output / "submission.zip"
        with ZipFile(archive, "w", compression=ZIP_DEFLATED, compresslevel=1) as destination:
            for name in FILES:
                destination.write(bundle / name, name)
        extracted = staging / "extracted"
        with ZipFile(archive) as source:
            if tuple(source.namelist()) != FILES:
                raise ValueError("Unexpected file layout in the submission")
            source.extractall(extracted)
        model = import_file(extracted / "model.py", "_salad_global_model").get_model()
        model.load_state_dict(torch.load(extracted / "model.pt", map_location="cpu", weights_only=True, mmap=True))
        preprocess = import_file(extracted / "preprocess.py", "_salad_global_preprocess")
        verify_course_api(model, preprocess, args.test_metadata, staging, test)
        metrics = {"variant": VARIANT, "source_archive_sha256": parent["archive_sha256"],
                   "archive_bytes": archive.stat().st_size, "archive_sha256": digest(archive),
                   "retrieval": parameters}
        for split, samples in (("test", test), ("validation", validation)):
            reference_csv = args.comparison_run / VARIANT / f"{split}_predictions.csv"
            metrics[split] = evaluate(model, reference_csv, samples, output, split)
            print(split, json.dumps(metrics[split]), flush=True)
        (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        output.rename(args.output)
    print(f"Verified archive saved to {args.output / 'submission.zip'}", flush=True)


if __name__ == "__main__":
    main()
