"""Evaluate the fine-tuned encoder with a freshly encoded retrieval gallery."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from image2gps.data import GPSFrame, read_manifest, split_training
from image2gps.retrieval import HeadingRetrieval, descriptor
from image2gps.train import write_predictions
from scripts.run_dinov2_partial_finetune import cache_hashes, encode_suffix, heading_errors_deg, prefix_features, token_batch
from scripts.run_heading_retrieval import add_retrieval_arguments, build_prototypes, cached_clean_views, cell, error_summary, image_anchor_ids, summarize
from scripts.run_patch_reranking import patch_feature_model
from scripts.run_retrieval_positions import read_predictions
from scripts.run_zone_query_ablation import save_csv
from submission.verify_submission import reference_model


def retrieval_layer(config, samples, features, frame, args):
    width = config["hidden_size"]
    descriptors = descriptor(features, width)
    anchors, points, prototypes, headings = build_prototypes(samples, descriptors, frame, args.anchor_width_m, args.heading_bins)
    retrieval = HeadingRetrieval(**config)
    retrieval.load_state_dict({"anchor_ids": anchors, "locations": points, "prototypes": prototypes,
                               "reference_headings": headings, "image_descriptors": descriptors,
                               "image_anchor_ids": image_anchor_ids(samples, frame, args.anchor_width_m, args.heading_bins),
                               "image_headings": torch.tensor([sample.heading for sample in samples]),
                               "image_patches": F.normalize(features[:, 6 * width:].reshape(-1, 16, width), dim=2)})
    return retrieval.eval()


def validation_groups(samples, baseline):
    groups = defaultdict(list)
    for index, sample in enumerate(samples):
        groups[sample.recording.partition("/")[0]].append(index)
    groups["incumbent-worst-60"] = sorted(range(len(baseline)), key=lambda i: float(baseline[i]["error_m"]))[-60:]
    return {"all": list(range(len(samples))), **groups}


def validation_metrics(name, rows, groups):
    for group, indices in groups.items():
        errors = [float(rows[i]["error_m"]) for i in indices]
        yield {"variant": name, "split": "validation", "metric": "gps_error_m", "group": group, **error_summary(errors)}
        if "heading_error_deg" in rows[0]:
            angles = [float(rows[i]["heading_error_deg"]) for i in indices]
            yield {"variant": name, "split": "validation", "metric": "heading_error_deg", "group": group,
                   **error_summary(angles)}


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_retrieval_arguments(parser)
    parser.add_argument("--deployment-run", type=Path, required=True)
    parser.add_argument("--fine-tune-run", type=Path, required=True)
    parser.add_argument("--prefix-cache-dir", type=Path, default=Path("data/.dinov2-block-prefix-cache"))
    parser.add_argument("--prefix-batch-size", type=int, default=32)
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--skip-frozen-control", action="store_true")
    parser.add_argument("--checkpoint-epochs", type=int, nargs="+", help="compare the saved epoch snapshots")
    parser.add_argument("--device", choices=("mps", "cpu", "cuda"), default="mps")
    args = parser.parse_args()
    protected = args.feature_cache_dir.resolve()
    if args.output.exists() or any(path.resolve().is_relative_to(protected) for path in (args.output, args.prefix_cache_dir)):
        parser.error("Use a new output directory and keep new data outside the original feature cache")
    if args.checkpoint_epochs and (min(args.checkpoint_epochs) < 1 or len(set(args.checkpoint_epochs)) != len(args.checkpoint_epochs)):
        parser.error("Checkpoint epochs must be positive and distinct")
    torch.set_num_threads(4)
    before = cache_hashes(protected)
    checkpoint = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    frame = GPSFrame(**checkpoint["gps_frame"])
    config = json.loads((args.deployment_run / "metrics.json").read_text(encoding="utf-8"))["deployment_gate"]
    training, validation = split_training(read_manifest(args.data_dir / "train.csv", require_heading=True), 0.2, 5, args.seed)
    if [sample.name for sample in validation] != checkpoint["validation_images"]:
        raise ValueError("Validation split does not match checkpoint")
    test = read_manifest(args.data_dir / "test.csv", require_heading=False)
    splits = {"training": training, "validation": validation, "test": test}
    support = Counter(cell(frame.encode(sample.gps), 20 / frame.scale_m) for sample in training)
    current = reference_model(checkpoint)
    split_at = len(current.backbone.encoder.layer) - args.blocks
    device = torch.device(args.device)
    base_val = read_predictions(args.deployment_run / "validation_predictions.csv", validation)
    groups = validation_groups(validation, base_val)
    heading_labels = torch.tensor([sample.heading for sample in validation])
    args.output.mkdir(parents=True)
    summary = list(validation_metrics("incumbent", base_val, groups))
    base_test = read_predictions(args.deployment_run / "test_predictions.csv", test)
    summary.append({"variant": "incumbent", "split": "test", "metric": "gps_error_m", "group": "all",
                    **error_summary([float(row["error_m"]) for row in base_test])})
    tuned_mode = f"unfreeze-{args.blocks}"
    cases = [(tuned_mode, tuned_mode, "checkpoint.pt", args.output)]
    if args.checkpoint_epochs:
        cases = [(f"epoch-{epoch:02d}", tuned_mode, f"epoch-{epoch:02d}.pt", args.output / f"epoch-{epoch:02d}")
                 for epoch in args.checkpoint_epochs]
    if not args.skip_frozen_control:
        cases.insert(0, ("frozen-control", "frozen-control", "checkpoint.pt", args.output))
    prefixes = None
    for name, mode, filename, destination in cases:
        path = args.fine_tune_run / mode / filename
        trained_checkpoint = torch.load(path, weights_only=True, map_location="cpu")
        if trained_checkpoint["model_info"]["fine_tuned_last_blocks"] not in (0, args.blocks):
            raise ValueError("Trained suffix does not match the requested split")
        model = reference_model(trained_checkpoint)
        features = {}
        if mode == "frozen-control":
            spatial = patch_feature_model(current)
            for split, samples in splits.items():
                features[split] = cached_clean_views(spatial, samples, frame, args, split)
        else:
            if prefixes is None:
                prefixes = {split: prefix_features(args, current, samples, frame, device, split, split_at)
                            for split, samples in splits.items()}
            (destination / "features").mkdir(parents=True)
            model.to(device)
            for split, tokens in prefixes.items():
                batches = [encode_suffix(model, token_batch(tokens, 0, indices.numpy(), device), split_at,
                                         include_patches=True).cpu()
                           for indices in torch.arange(tokens.shape[1]).split(args.prefix_batch_size)]
                features[split] = torch.cat(batches)
                torch.save(features[split], destination / "features" / f"{split}.pt")
                print(f"{name}: saved fine-tuned {split} features", flush=True)
            model.to("cpu")
        retrieval = retrieval_layer(config, training, features["training"], frame, args)
        del features["training"]
        for split, samples in splits.items():
            if split == "training":
                continue
            chunks = features[split].split(32)
            predictions = [model.predict_embeddings(batch[:, :6 * model.hidden_size]) for batch in chunks]
            outputs = [retrieval(batch, heads) for batch, heads in zip(chunks, predictions, strict=True)]
            positions = torch.cat([output[0] for output in outputs])
            weights = torch.cat([output[1] for output in outputs])
            rows, metrics = summarize(name, split, samples, positions, frame, support, [])
            for row, weight in zip(rows, weights.tolist()):
                row["retrieval_weight"] = weight
            if split == "validation":
                yaw = torch.cat([head["heading"] for head in predictions])
                errors = heading_errors_deg(yaw, heading_labels)
                actual_yaw = torch.atan2(heading_labels[:, 0], heading_labels[:, 1]).rad2deg().remainder(360)
                predicted_yaw = torch.atan2(yaw[:, 0], yaw[:, 1]).rad2deg().remainder(360)
                for row, actual, prediction, error in zip(rows, actual_yaw.tolist(), predicted_yaw.tolist(), errors.tolist(), strict=True):
                    row.update(heading_deg=actual, predicted_heading_deg=prediction, heading_error_deg=error)
                metrics = [row for row in metrics if row["group"] != "all"] + list(validation_metrics(name, rows, groups))
            write_predictions(destination / f"{split}_{mode}.csv", rows)
            summary.extend(metrics)
            overall = next(row for row in metrics if row["group"] == "all" and row["metric"] == "gps_error_m")
            heading = next((row["mean"] for row in metrics if row["group"] == "all" and row["metric"] == "heading_error_deg"), None)
            print(split, name, " / ".join(f"{overall[k]:.2f}" for k in ("mean", "p50", "p90")),
                  f" | heading MAE {heading:.2f}°" if heading is not None else "", flush=True)
    if before != cache_hashes(protected):
        raise ValueError("An original feature file changed during retrieval evaluation")
    save_csv(args.output / "summary.csv", summary)
    if args.checkpoint_epochs:
        metrics = [row for row in summary if row["split"] == "validation" and row["group"] == "all"
                   and row["metric"] == "gps_error_m" and row["variant"].startswith("epoch-")]
        winner = min(metrics, key=lambda row: row["mean"])
        selection = {"checkpoint": str(args.fine_tune_run / tuned_mode / f"{winner['variant']}.pt"),
                     "refreshed_run": str(args.output / winner["variant"]), "validation_gps": winner}
        (args.output / "selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(before)} original cache files are byte-for-byte unchanged", flush=True)


if __name__ == "__main__":
    main()
