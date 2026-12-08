"""Compare shared GPS regression with pooled and spatial per-zone hypotheses."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import fmean

import torch

from image2gps.data import GPSFrame, distance_m, read_manifest, split_training
from image2gps.location_batches import InterleavedLocationBatchSampler
from image2gps.train import write_predictions
from image2gps.zone_queries import ZONE_HEADS, ZoneQueryHeads, geographic_targets, zone_query_loss
from scripts.run_bearing_gps_ablation import prepare, turning_pairs
from scripts.run_heading_retrieval import add_retrieval_arguments, cached_clean_views, cell, error_summary, summarize
from scripts.run_patch_reranking import patch_feature_model
from scripts.run_retrieval_positions import read_predictions
from submission.verify_submission import reference_model


@torch.no_grad()
def predict(model, features):
    outputs = [model(batch) for batch in features.split(128)]
    return torch.cat([output["position"] for output in outputs]), torch.cat([output["heading"] for output in outputs])


def train_head(args, mode, seed, original, frame, training, train_views, validation, validation_views):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    model = ZoneQueryHeads(original.hidden_size, original.zone_cells, original.zone_width, mode)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    sampler = InterleavedLocationBatchSampler(training, frame, 20, args.fit_batch_size, seed, balance_exponent=0.5)
    positions = torch.tensor([frame.encode(sample.gps) for sample in training], dtype=torch.float32)
    validation_gps = torch.tensor([frame.encode(sample.gps) for sample in validation], dtype=torch.float32)
    headings = torch.tensor([sample.heading for sample in training], dtype=torch.float32)
    targets = geographic_targets(positions, model.centers, model.width, 14 / frame.scale_m)
    best = float("inf")
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        accumulated_loss = 0.0
        for indices in sampler:
            views = torch.randint(len(train_views), (len(indices),), generator=generator)
            predictions = model(train_views[views, indices])
            loss = zone_query_loss(predictions, positions[indices], headings[indices], targets[indices])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
            optimizer.step()
            accumulated_loss += loss.item() * len(indices)
        model.eval()
        prediction, _ = predict(model, validation_views)
        mean_gps_error = (prediction - validation_gps).norm(dim=-1).mean().item() * frame.scale_m
        history.append({"epoch": epoch, "train_loss": accumulated_loss / sampler.size, "validation_mean_m": mean_gps_error})
        if mean_gps_error < best:
            best = mean_gps_error
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            best_epoch = epoch
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f"{mode} seed {seed} epoch {epoch}: {mean_gps_error:.2f} m validation mean", flush=True)
    model.load_state_dict(best_state)
    destination = args.output / f"{mode}-{seed}"
    destination.mkdir()
    torch.save({"state_dict": best_state, "mode": mode, "seed": seed, "epoch": best_epoch,
                "hidden_size": original.hidden_size, "zone_cells": original.zone_cells, "zone_width": original.zone_width,
                "source_checkpoint": str(args.checkpoint)}, destination / "head.pt")
    report = {"trainable": sum(parameter.numel() for parameter in model.parameters()), "best_epoch": best_epoch,
              "history": history}
    return model, report


def output_rows(variant, seed, split, samples, frame, predicted, angles, original, deployed, weights, support, tail):
    groups = defaultdict(list)
    for i, sample in enumerate(samples):
        groups[sample.recording.partition("/")[0] or split].append(i)
    pairs = turning_pairs(samples)
    metrics = []
    predictions = {}
    for stage, position in (("neural", predicted), ("fixed-retrieval", deployed + (1 - weights[:, None]) * (predicted - original))):
        rows, stats = summarize(variant, split, samples, position, frame, support, [])
        coordinates = [(row["predicted_latitude"], row["predicted_longitude"]) for row in rows]
        if tail:
            groups["incumbent-worst-60"] = tail
        stats.extend({"variant": variant, "split": split, "metric": "gps_error_m", "group": group,
                      **error_summary([rows[i]["error_m"] for i in indices])} for group, indices in groups.items())
        if pairs:
            stats.append({"variant": variant, "split": split, "metric": "turning_view_gap_m", "group": "all",
                          **error_summary([distance_m(coordinates[i], coordinates[j]) for i, j in pairs])})
        if angles is not None and split == "validation" and stage == "neural":
            heading_labels = torch.tensor([sample.heading for sample in samples], dtype=angles.dtype)
            delta = torch.atan2(angles[:, 0], angles[:, 1]) - torch.atan2(heading_labels[:, 0], heading_labels[:, 1])
            error = torch.atan2(delta.sin(), delta.cos()).abs().rad2deg().tolist()
            stats.append({"variant": variant, "split": split, "metric": "heading_error_deg", "group": "all",
                          **error_summary(error)})
        metrics.extend({**row, "stage": stage, "seed": seed} for row in stats)
        predictions[stage] = rows
        overall = next(row for row in stats if row["metric"] == "gps_error_m" and row["group"] == "all")
        print(split, stage, variant, seed, " / ".join(f"{overall[k]:.2f}" for k in ("mean", "p50", "p90")), flush=True)
    return metrics, predictions


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def average_seeds(rows):
    by_model = defaultdict(list)
    keys = ("variant", "split", "metric", "group", "stage", "count")
    for row in rows:
        by_model[tuple(row[key] for key in keys)].append(row)
    return [{**dict(zip(keys, key)), "seeds": len(members),
             **{column: fmean(row[column] for row in members) for column in ("mean", "p50", "p90")}}
            for key, members in by_model.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_retrieval_arguments(parser)
    parser.add_argument("--deployment-run", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--fit-batch-size", type=int, default=64)
    parser.add_argument("--fit-seeds", nargs="+", type=int, default=(5190, 5191))
    args = parser.parse_args()
    if min(args.epochs, args.fit_batch_size) < 1 or len(set(args.fit_seeds)) != len(args.fit_seeds) or args.output.exists():
        parser.error("Use positive epochs and batch size, distinct fit seeds, and a new output directory")
    torch.set_num_threads(4)
    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    frame = GPSFrame(**checkpoint["gps_frame"])
    original = patch_feature_model(reference_model(checkpoint))
    train, val = split_training(read_manifest(args.data_dir / "train.csv", require_heading=True), 0.2, 5, args.seed)
    if [sample.name for sample in val] != checkpoint["validation_images"]:
        raise ValueError("Validation split differs from the source checkpoint")
    test = read_manifest(args.data_dir / "test.csv", require_heading=False)
    args.output.mkdir(parents=True)
    training = cached_clean_views(original, train, frame, args, "training", all_views=True)
    folds = {}
    support = Counter(cell(frame.encode(sample.gps), 20 / frame.scale_m) for sample in train)
    rows = []
    for split, samples in (("validation", val), ("test", test)):
        features = cached_clean_views(original, samples, frame, args, split)
        _, _, heading, baseline = prepare(original, features)
        baseline = baseline.double()
        saved = read_predictions(args.deployment_run / f"{split}_predictions.csv", samples)
        neural_saved = read_predictions(args.checkpoint.parent / f"{split}_predictions.csv", samples)
        if any(distance_m(frame.decode(pos), (float(row["predicted_latitude"]), float(row["predicted_longitude"]))) > 0.02
               for pos, row in zip(baseline.tolist(), neural_saved)):
            raise ValueError("Cached base features did not reproduce the neural predictions")
        deployed = torch.tensor([frame.encode((float(row["predicted_latitude"]), float(row["predicted_longitude"])))
                                 for row in saved], dtype=torch.float64)
        weights = torch.tensor([float(row["retrieval_weight"]) for row in saved], dtype=torch.float64)
        tail = sorted(range(len(saved)), key=lambda i: float(saved[i]["error_m"]))[-60:] if split == "validation" else []
        folds[split] = samples, features, baseline, deployed, weights, tail
        metrics, predictions = output_rows("incumbent", "deployed", split, samples, frame, baseline, heading, baseline,
                                           deployed, weights, support, tail)
        rows.extend(metrics)
        for stage, values in predictions.items():
            write_predictions(args.output / f"{split}_{stage}_incumbent.csv", values)
    report = {}
    for mode in ZONE_HEADS:
        for seed in args.fit_seeds:
            head, diagnostics = train_head(args, mode, seed, original, frame, train, training, val, folds["validation"][1])
            report[f"{mode}-{seed}"] = diagnostics
            for split, (samples, features, baseline, deployed, weights, tail) in folds.items():
                predicted, heading = predict(head, features)
                metrics, predictions = output_rows(mode, seed, split, samples, frame, predicted.double(), heading, baseline,
                                                   deployed, weights, support, tail)
                rows.extend(metrics)
                for stage, values in predictions.items():
                    write_predictions(args.output / f"{mode}-{seed}" / f"{split}_{stage}.csv", values)
            save_csv(args.output / "per_seed.csv", rows)
            (args.output / "training.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    save_csv(args.output / "summary.csv", average_seeds(rows))


if __name__ == "__main__":
    main()
