"""Evaluate the archived DINOv2-S prototype submission on five photo rounds."""

import argparse
from collections import defaultdict
from dataclasses import asdict
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from image2gps.data import GPSFrame, ImageGPSDataset, distance_m, read_manifest, split_training
from image2gps.features import EmbeddingDataset
from image2gps.location_batches import InterleavedLocationBatchSampler
from image2gps.model import make_dinov2_model
from image2gps.retrieval import HeadingRetrieval, descriptor
from image2gps.train import run_epoch
from image2gps.zones import make_zone_grid
from scripts.evaluate_salad_prototype_cv import aggregate, gallery_exclusions
from scripts.run_heading_retrieval import build_prototypes
from scripts.run_retrieval_positions import read_predictions
from scripts.run_zone_query_ablation import save_csv
from submission.verify_submission import reference_model


def prototype_bank(config, frame, samples, features):
    mapping, centers, prototypes, headings = build_prototypes(
        samples, descriptor(features, config["hidden_size"]), frame, 10, 8,
    )
    retrieval = HeadingRetrieval(**{
        **config, "anchors": len(centers), "prototypes": len(prototypes), "scale_m": frame.scale_m,
    })
    retrieval.load_state_dict({"anchor_ids": mapping, "locations": centers,
                               "prototypes": prototypes, "reference_headings": headings})
    return retrieval.eval()


@torch.inference_mode()
def check_original(checkpoint, config, train, val, train_features, val_features, deployment):
    """Verify feature order and the retrieval path against the archived model."""
    frame = GPSFrame(**checkpoint["gps_frame"])
    head = reference_model(checkpoint)
    bank = prototype_bank(config, frame, train, train_features)
    position, blend = bank(val_features, head.predict_embeddings(val_features))
    saved = read_predictions(deployment / "validation_predictions.csv", val)
    differences = [
        distance_m(frame.decode(x), (float(row["predicted_latitude"]), float(row["predicted_longitude"])))
        for x, row in zip(position.tolist(), saved)
    ]
    if max(differences) > 0.05:
        raise ValueError(f"The archived deployment differs by up to {max(differences):.4f} m")
    expected_blend = torch.tensor([float(row["retrieval_weight"]) for row in saved], dtype=blend.dtype)
    torch.testing.assert_close(blend, expected_blend, atol=0.0001, rtol=0)
    print(f"Archived submission reproduced to {max(differences):.4f} m maximum difference", flush=True)


def fit_head(checkpoint, samples, frame, features, batch_size):
    settings = checkpoint["model_info"]
    seed = checkpoint["training_seed"]
    torch.manual_seed(seed)
    model = make_dinov2_model(
        config=settings["backbone_config"], pooling=settings["dino_pooling"],
        contiguous_pooling=settings["contiguous_pooling"], heading_gem=settings["heading_gem"],
        zone_grid=make_zone_grid(samples, frame, settings["zone_grid"]["size_m"], mode=settings["zone_grid"]["mode"]),
        zone_refiner_widths=settings.get("zone_refiner_widths", (128,)),
    )
    dataset = EmbeddingDataset(ImageGPSDataset(samples, frame), features, seed)
    sampler = InterleavedLocationBatchSampler(
        samples, frame, checkpoint["batch_grid_size_m"], batch_size, seed, checkpoint["video_view_cap"],
        balance_exponent=checkpoint.get("location_balance_exponent", 0.5),
    )
    loader = DataLoader(dataset, batch_sampler=sampler, generator=torch.Generator().manual_seed(seed))
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=checkpoint["learning_rates"]["heads"], weight_decay=0.001,
    )
    for epoch in range(1, checkpoint["epoch"] + 1):
        metrics, _ = run_epoch(model, loader, frame, torch.device("cpu"), heading_weight=checkpoint["heading_weight"],
                               supervised=True, optimizer=optimizer, zone_weight=checkpoint["zone_loss_weight"])
        if epoch % 5 == 0 or epoch == checkpoint["epoch"]:
            print(f"  epoch {epoch:02d} training loss {metrics['loss']:.4f}", flush=True)
    return model.eval()


@torch.inference_mode()
def evaluate_fold(name, model, frame, config, references, queries, reference_features, query_features):
    """Apply fixed gates, rebuilding prototypes from the eligible gallery in each regime."""
    heads = model.predict_embeddings(query_features)
    cache = {}
    rows = []
    for (regime, excluded), indices in gallery_exclusions(references, queries).items():
        if excluded not in cache:
            mask = torch.ones(len(references), dtype=torch.bool)
            if excluded:
                mask[list(excluded)] = False
            selected = mask.nonzero().flatten().tolist()
            cache[excluded] = prototype_bank(config, frame, [references[i] for i in selected],
                                            reference_features[selected])
        outputs = {key: value[indices] for key, value in heads.items()}
        retrieved, gate = cache[excluded](query_features[indices], outputs)
        for variant, positions in (("dino-prototype", retrieved), ("fold-regression-control", outputs["position"])):
            for i, point, weight in zip(indices, positions.tolist(), gate.tolist()):
                sample = queries[i]
                gps = frame.decode(point)
                rows.append({"round": name, "regime": regime, "variant": variant, "seed": 5190,
                             "image": sample.name, "attempt": sample.recording, "excluded_photos": len(excluded),
                             "predicted_latitude": gps[0], "predicted_longitude": gps[1], "latitude": sample.gps[0],
                             "longitude": sample.gps[1], "error_m": distance_m(gps, sample.gps),
                             "retrieval_weight": weight if variant == "dino-prototype" else 0.0})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed-session-holdout"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--deployment", type=Path, default=Path("runs/submission-soft-40m-heading-retrieval"))
    for argument in ("training-features", "validation-features", "additional-views", "output"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.output.exists() or args.batch_size < 1:
        parser.error("Use a new output directory and a positive batch size")
    torch.set_num_threads(4)
    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    settings = json.loads((args.deployment / "metrics.json").read_text())["deployment_gate"]
    if settings.get("images") or settings.get("patch_weight") or any(
        checkpoint.get(key) for key in ("pair_batches", "pair_weight", "warm_start")
    ):
        raise ValueError("This evaluator requires the original prototype retrieval and unpaired soft-zone heads")
    samples = read_manifest(args.data_dir / "train.csv", require_heading=True)
    train, val = split_training(samples, 0.2, 5, 5190)
    if [sample.name for sample in val] != checkpoint["validation_images"]:
        raise ValueError("The validation manifest differs from the original checkpoint")
    original_train = torch.load(args.training_features, weights_only=True, map_location="cpu", mmap=True)
    original_val = torch.load(args.validation_features, weights_only=True, map_location="cpu", mmap=True)
    extra = torch.load(args.additional_views, weights_only=True, map_location="cpu")
    width = 6 * settings["hidden_size"]
    if (original_train.shape != (3, len(train), width) or original_val.shape != (1, len(val), width)
            or extra["features"].shape != (2, len(val), width) or extra["images"] != checkpoint["validation_images"]):
        raise ValueError("Feature banks are incompatible with the original manifest")
    check_original(checkpoint, settings, train, val, original_train[0], original_val[0], args.deployment)
    features = torch.cat((original_train, torch.cat((original_val, extra["features"]))), dim=1)
    samples = train + val
    rounds = defaultdict(list)
    for i, sample in enumerate(samples):
        if not sample.is_video_frame:
            rounds[sample.recording.partition("/")[0]].append(i)
    if sum(map(len, rounds.values())) != 1636 or len(rounds) != 5:
        raise ValueError("Expected the report's five rounds and 1,636 held-out photos")

    args.output.mkdir(parents=True)
    (args.output / "config.json").write_text(json.dumps({
        "arguments": vars(args), "retrieval": settings, "head_epochs": checkpoint["epoch"],
        "head_seed": checkpoint["training_seed"],
    }, default=str, indent=2) + "\n")
    all_rows = []
    for name, held_out in sorted(rounds.items()):
        held = set(held_out)
        gallery = [i for i in range(len(samples)) if i not in held]
        training = [samples[i] for i in gallery]
        queries = [samples[i] for i in held_out]
        frame = GPSFrame.fit(training)
        print(f"{name}: refitting heads with {len(training)} images, holding out {len(held_out)}", flush=True)
        model = fit_head(checkpoint, training, frame, features[:, gallery], args.batch_size)
        torch.save({"heads": {key: tensor for key, tensor in model.state_dict().items() if not key.startswith("backbone.")},
                    "gps_frame": asdict(frame), "zone_cells": model.zone_cells.tolist()}, args.output / f"{name}.pt")
        rows = evaluate_fold(name, model, frame, settings, training, queries, features[0, gallery], features[0, held_out])
        all_rows.extend(rows)
        _, fold_summary = aggregate(rows)
        for row in fold_summary:
            if row["round"] == name and row["variant"] == "dino-prototype":
                print(f"  {row['regime']}: {row['mean']:.2f} m mean", flush=True)
        save_csv(args.output / "predictions.csv", all_rows)
    _, summary = aggregate(all_rows)
    save_csv(args.output / "summary.csv", summary)
    for row in summary:
        if row["round"] == "pooled":
            print(row["regime"], row["variant"], " / ".join(f"{row[k]:.2f}" for k in ("mean", "p50", "p90")), flush=True)


if __name__ == "__main__":
    main()
