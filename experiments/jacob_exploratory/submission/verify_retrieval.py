"""Checks for a retrieval bundle from export_retrieval.py (complements verify_submission.py).

1. model.pt loads through the course evaluator's own lenient loader, and every tensor,
   including the retrieval buffers, is actually loaded (no silent zero database).
2. Hidden-label contract: identical predictions when the CSV's GPS columns are zeroed.
3. Batch sizes 1, 4 and 32 give the same predictions.
4. Predictions match an offline recomputation from cached features and the trainer's saved
   regression predictions (same split, same k, T and blend weight).
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch
from torch.nn import functional as F

from image2gps.data import distance_m
from scripts.retrieval_eval import load
from submission.export_retrieval import geo_descriptor, regression_heading, regression_hidden_layer
from scripts.retrieval_robustness import predict
from submission.export_submission import import_file


def evaluator_loader(path):
    spec = importlib.util.spec_from_file_location("_course_eval", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--csv", type=Path, default=Path("data/class_sample/metadata.csv"))
    parser.add_argument("--evaluator", type=Path, default=Path("data/eval_project_a.py"))
    parser.add_argument("--regression-predictions", type=Path, help="trainer test_predictions.csv for the same CSV rows")
    parser.add_argument("--checkpoint", type=Path, help="the regression checkpoint the bundle was exported from")
    args = parser.parse_args()

    files = sorted(p.name for p in args.bundle.iterdir() if p.is_file())
    assert files == ["model.pt", "model.py", "preprocess.py"], files
    size_mb = (args.bundle / "model.pt").stat().st_size / 1e6
    print(f"Bundle files {files}; model.pt {size_mb:.1f} MB")
    source = (args.bundle / "model.py").read_text(encoding="utf-8") + (args.bundle / "preprocess.py").read_text(encoding="utf-8")
    for banned in ("import transformers", "from transformers", "timm", "faiss", "requests", "urllib"):
        assert banned not in source, banned

    model_module = import_file(args.bundle / "model.py", "_vr_model")
    preprocess = import_file(args.bundle / "preprocess.py", "_vr_preprocess")
    course = evaluator_loader(args.evaluator)
    model = course._instantiate_model(model_module)
    weights = torch.load(args.bundle / "model.pt", map_location="cpu", weights_only=True)
    loaded = course._load_checkpoint(model, str(args.bundle / "model.pt"))
    assert len(weights) == len(model.state_dict()), "state dict size mismatch"
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, weights[name]), f"{name} was not loaded by the course loader"
    print(f"Course loader: all {len(weights)} tensors loaded, retrieval database "
          f"{tuple(weights['retrieval_descriptors'].shape)}")

    images, _ = preprocess.prepare_data(str(args.csv))
    start = time.perf_counter()
    predicted = [p for batch in images.split(4) for p in loaded.predict(list(batch))]
    elapsed = time.perf_counter() - start
    assert len(predicted) == len(images) and all(math.isfinite(v) for p in predicted for v in p)
    for batch_size in (1, 32):
        other = [p for batch in images.split(batch_size) for p in loaded.predict(batch)]
        assert max(distance_m(a, b) for a, b in zip(predicted, other)) < 0.05
    print("Batch sizes 1, 4 and 32: equivalent predictions.")

    with args.csv.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        cols, rows = reader.fieldnames, list(reader)
    with TemporaryDirectory() as directory:
        masked = Path(directory) / "metadata.csv"
        with masked.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=cols)
            writer.writeheader()
            for row in rows:
                writer.writerow({**row, cols[0]: str((args.csv.parent / row[cols[0]]).resolve()),
                                 "Latitude": "0", "Longitude": "0"})
        masked_images, masked_labels = preprocess.prepare_data(str(masked))
    assert torch.equal(images, masked_images) and not masked_labels.any()
    masked_pred = [p for batch in masked_images.split(4) for p in loaded.predict(list(batch))]
    assert max(distance_m(a, b) for a, b in zip(predicted, masked_pred)) == 0.0
    print("Hidden-label simulation: identical predictions with all GPS labels zeroed.")

    labels = [(float(r["Latitude"]), float(r["Longitude"])) for r in rows]
    mean_error = sum(distance_m(p, t) for p, t in zip(predicted, labels)) / len(labels)
    print(f"Mean error on {args.csv}: {mean_error:.3f} m; CPU predict {elapsed:.2f} s "
          f"({1000 * elapsed / len(images):.1f} ms/image)")

    if args.regression_predictions:
        cfg = model_module.RETRIEVAL
        test = load("data/.retrieval-features", "test")
        assert [Path(n).name for n in test["names"]] == [r[cols[0]] for r in rows], "row order differs"
        db = [load("data/.retrieval-features", s) for s in cfg["database_splits"]]
        feats = torch.cat([d["features"][~d["is_video_frame"]] if cfg["photos_only"] else d["features"] for d in db])
        gps = torch.cat([d["gps"][~d["is_video_frame"]] if cfg["photos_only"] else d["gps"] for d in db])
        geo = cfg.get("geo_weight", 0.0)
        hidden = regression_hidden_layer(torch.load(args.checkpoint, map_location="cpu", weights_only=True)) if geo else None
        sims = (geo_descriptor(test["features"], cfg["parts"], hidden, geo)
                @ geo_descriptor(feats, cfg["parts"], hidden, geo).T)
        if cfg.get("video_penalty"):
            is_video = torch.cat([d["is_video_frame"][~d["is_video_frame"]] if cfg["photos_only"] else d["is_video_frame"]
                                  for d in db])
            assert int(is_video.sum()) == cfg["video_count"]
            sims = sims - cfg["video_penalty"] * is_video.float()[None, :]
        if cfg.get("heading_bonus"):
            db_heading = torch.cat([d["heading"][~d["is_video_frame"]] if cfg["photos_only"] else d["heading"]
                                    for d in db]).float()
            if cfg["heading_source"] == "dedicated":
                # Recompute the separate heading predictor by hand from the tensors in model.pt.
                x = (test["features"].float() - weights["heading_mean"]) / weights["heading_std"]
                h = F.gelu(x @ weights["heading_net.1.weight"].T + weights["heading_net.1.bias"])
                logits = h @ weights["heading_net.4.weight"].T + weights["heading_net.4.bias"]
                q_heading = logits.softmax(1) @ weights["heading_bins"]
            else:
                ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
                q_heading = regression_heading(ckpt)(test["features"])
            assert torch.allclose(db_heading, weights["retrieval_headings"]), "database headings differ"
            sims = sims + cfg["heading_bonus"] * (q_heading @ db_heading.T)
        retrieved = predict(sims, gps, cfg["k"], cfg["temperature"])
        with args.regression_predictions.open(encoding="utf-8") as f:
            reg = {Path(r["image"]).name: r for r in csv.DictReader(f)}
        regressed = np.array([[float(reg[r[cols[0]]]["predicted_latitude"]), float(reg[r[cols[0]]]["predicted_longitude"])]
                              for r in rows])
        w = cfg["retrieval_weight"]
        offline = w * retrieved + (1 - w) * regressed
        gap = max(distance_m(tuple(a), tuple(b)) for a, b in zip(offline, predicted))
        print(f"Max distance from offline recomputation: {gap:.4f} m")
        assert gap < 0.25, "exported predictions differ from the offline pipeline"
    print("PASS: retrieval bundle checks.")


if __name__ == "__main__":
    main()
