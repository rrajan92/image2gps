"""Train the two-head model or export predictions from a checkpoint."""

import argparse
import csv
from dataclasses import asdict
import json
import math
from pathlib import Path
import statistics

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .data import GPSFrame, ImageGPSDataset, distance_m, read_manifest, split_training
from .features import embedding_loader, embedding_subset_loaders
from .location_batches import location_batches
from .metrics import format_gps_metrics
from .model import DINO_GPS_CORRECTIONS, DINO_POOLING, Dinov2ImageGPSModel, ImageGPSModel, make_dinov2_model
from .pairs import pair_consistency, paired_batches
from .zones import make_zone_grid, zone_loss, zone_targets


def make_loader(samples, gps_frame, args, device, *, training=False):
    dataset = ImageGPSDataset(samples, gps_frame, augment=training)
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=training,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
        generator=torch.Generator().manual_seed(args.seed) if training else None,
    )


def run_epoch(model, loader, gps_frame, device, *, heading_weight, supervised, optimizer=None,
              pair_weight=0.0, zone_weight=0.25):
    training = optimizer is not None
    with_heading = supervised and heading_weight > 0
    model.train(training)
    total_loss = 0.0
    supervised_count = 0
    predictions = []
    heading_errors = []
    origin_errors = []
    zone_covered = 0
    zone_correct = 0
    with torch.set_grad_enabled(training):
        for batch in loader:
            if training:
                optimizer.zero_grad(set_to_none=True)
            cached = "embedding" in batch
            inputs = batch["embedding" if cached else "image"].to(device, non_blocking=device.type == "cuda")
            predict = model.predict_embeddings if cached else model
            outputs = predict(inputs, include_heading=with_heading)
            zoned = "zone_logits" in outputs
            if supervised or zoned:
                positions = batch["position"].to(device)
            if zoned:
                indices, covered = zone_targets(positions, model.zone_cells, model.zone_width)
            if supervised:
                loss = (
                    zone_loss(model, outputs, positions, indices, covered, zone_weight, training=training)
                    if zoned else F.smooth_l1_loss(outputs["position"], positions)
                )
                if with_heading:
                    headings = batch["heading"].to(device)
                    loss = loss + heading_weight * F.mse_loss(outputs["heading"], headings)
                if pair_weight:
                    loss = loss + pair_weight * pair_consistency(outputs["position"], batch["pair_indices"])
                total_loss += loss.detach().item() * len(inputs)
                supervised_count += len(inputs)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0, error_if_nonfinite=True)
                optimizer.step()
                continue

            if zoned:
                top_zones = outputs["zone_index"]
                matches = covered & (top_zones == indices)
                zone_covered += int(covered.sum().item())
                zone_correct += int(matches.sum().item())
                predicted_cells = model.zone_cells[top_zones].cpu().tolist()
                cell_hits = matches.cpu().tolist()
                cell_coverage = covered.cpu().tolist()

            if with_heading:
                predicted = outputs["heading"]
                predicted_angles = torch.atan2(predicted[:, 0], predicted[:, 1])
                observed_angles = torch.atan2(headings[:, 0], headings[:, 1])
                angle_delta = predicted_angles - observed_angles
                errors = torch.remainder(angle_delta + math.pi, 2 * math.pi) - math.pi
                batch_heading_errors = errors.abs().rad2deg().cpu().tolist()
                heading_errors.extend(batch_heading_errors)
                observed_degrees = observed_angles.rad2deg().cpu().tolist()
                predicted_degrees = predicted_angles.rad2deg().cpu().tolist()

            origin = (gps_frame.latitude, gps_frame.longitude)
            for index, (name, position, gps) in enumerate(zip(
                batch["name"], outputs["position"].cpu().tolist(), batch["gps"].tolist()
            )):
                latitude, longitude = gps_frame.decode(position)
                row = {
                    "image": name,
                    "predicted_latitude": latitude,
                    "predicted_longitude": longitude,
                    "latitude": gps[0],
                    "longitude": gps[1],
                    "error_m": distance_m((latitude, longitude), gps),
                }
                if with_heading:
                    row.update(
                        heading_deg=observed_degrees[index] % 360,
                        predicted_heading_deg=predicted_degrees[index] % 360,
                        heading_error_deg=batch_heading_errors[index],
                    )
                if zoned:
                    east, north = predicted_cells[index]
                    row.update(zone_east=east, zone_north=north,
                               zone_covered=cell_coverage[index], zone_correct=cell_hits[index])
                predictions.append(row)
                origin_errors.append(distance_m(origin, gps))

    metrics = {}
    if supervised:
        metrics["loss"] = total_loss / supervised_count
    if predictions:
        distances = [row["error_m"] for row in predictions]
        metrics.update(
            location_mean_m=statistics.fmean(distances),
            location_median_m=statistics.median(distances),
            location_p90_m=statistics.quantiles(distances, n=10, method="inclusive")[8] if len(distances) > 1 else distances[0],
            origin_baseline_mean_m=statistics.fmean(origin_errors),
        )
    if heading_errors:
        metrics["heading_mae_deg"] = statistics.fmean(heading_errors)
    if predictions and "zone_correct" in predictions[0]:
        metrics["zone_coverage"] = zone_covered / len(predictions)
        metrics["zone_accuracy"] = zone_correct / len(predictions)
    return metrics, predictions


def write_predictions(path, rows):
    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fit(args, device, output):
    samples = read_manifest(args.train_manifest, require_heading=True, image_root=args.data_dir)
    training, validation = split_training(samples, args.val_fraction, args.val_gap_seconds, args.seed)
    gps_frame = GPSFrame.fit(training)
    zone_grid = (
        make_zone_grid(training, gps_frame, args.zone_size_m, mode=args.zone_mode)
        if args.zone_size_m is not None else None
    )
    train_loader = make_loader(training, gps_frame, args, device, training=True)
    val_loader = make_loader(validation, gps_frame, args, device)
    start = torch.load(args.warm_start, map_location="cpu", weights_only=True) if args.warm_start else None
    model = (
        make_dinov2_model(
            config=start["model_info"]["backbone_config"] if start else None,
            pooling=args.dino_pooling, shared_residual=args.shared_residual, gps_correction=args.gps_correction,
            zone_grid=zone_grid, heading_gem=args.heading_gem, spatial_attention=args.spatial_attention,
            zone_refiner_widths=args.zone_refiner_widths or (128,),
        )
        if args.backbone == "dinov2-small"
        else ImageGPSModel(fine_tune=args.fine_tune, fine_tune_layer3=args.fine_tune_layer3)
    )
    if start is not None:
        if start["validation_images"] != [sample.name for sample in validation] or any(
            not math.isclose(value, start["gps_frame"][key], abs_tol=1e-8, rel_tol=1e-9)
            for key, value in asdict(gps_frame).items()
        ) or start["model_info"].get("zone_grid") != zone_grid:
            raise ValueError("Warm starting requires the original validation split, GPS frame, and zone grid")
        loaded = model.load_state_dict(start["model"], strict=False)
        if loaded.unexpected_keys or any(not key.startswith("spatial_attention.") for key in loaded.missing_keys):
            raise ValueError("Warm-start weights do not match the model's existing layers")
        print(f"Warm start from {args.warm_start} at epoch {start['epoch']}", flush=True)
        del start
    model = model.to(device)
    model_info = {
        "backbone": args.backbone,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total_parameters": sum(p.numel() for p in model.parameters()),
    }
    if isinstance(model, Dinov2ImageGPSModel):
        model_info["backbone_config"] = model.backbone.config.to_dict()
        model_info["dino_pooling"] = model.pooling
        model_info["heading_gem"] = args.heading_gem
        model_info["contiguous_pooling"] = model.contiguous_pooling
        model_info["shared_residual"] = args.shared_residual
        model_info["gps_correction"] = args.gps_correction
        model_info["spatial_attention"] = args.spatial_attention
        model_info["training_views_per_image"] = 3
        if zone_grid is not None:
            model_info["zone_grid"] = zone_grid
            model_info["zone_refiner_widths"] = model.zone_refiner_widths
    heads = [
        parameter
        for name, parameter in model.named_parameters()
        if not name.startswith("backbone.") and parameter.requires_grad
    ]
    learning_rates = {"heads": args.lr}
    parameter_groups = [{"params": heads, "lr": learning_rates["heads"]}]
    if args.fine_tune or args.fine_tune_layer3:
        learning_rates["layer4"] = args.lr * 0.1
        parameter_groups.append({"params": model.backbone.layer4.parameters(), "lr": learning_rates["layer4"]})
    if args.fine_tune_layer3:
        learning_rates["layer3"] = args.lr * 0.01
        parameter_groups.append({"params": model.backbone.layer3.parameters(), "lr": learning_rates["layer3"]})
    optimizer = torch.optim.AdamW(parameter_groups, lr=args.lr, weight_decay=1e-3)

    print(
        f"Device {device}, {len(training)} training and {len(validation)} validation images, "
        f"GPS scale {gps_frame.scale_m:.2f} m",
        flush=True,
    )
    if zone_grid is not None:
        print(f"GPS grid: {args.zone_size_m:g} m cells, {len(zone_grid['cells'])} occupied in training, "
              f"{args.zone_mode} decoding", flush=True)
    print(
        "Learning rates " + ", ".join(f"{name} {rate:.1e}" for name, rate in learning_rates.items()),
        flush=True,
    )
    print(
        f"{model_info['backbone']}: {model_info['trainable_parameters']:,} of "
        f"{model_info['total_parameters']:,} parameters trainable",
        flush=True,
    )
    if args.reuse_training_cache:
        source = read_manifest(args.data_dir / "train.csv", require_heading=True)
        source_training, _ = split_training(source, args.val_fraction, args.val_gap_seconds, args.seed)
        clean = make_loader(source_training, gps_frame, args, device)
        augmented = make_loader(source_training, gps_frame, args, device, training=True)
        train_loader, val_loader = embedding_subset_loaders(
            model, (clean, augmented, augmented), train_loader, val_loader, args, device,
        )
    elif isinstance(model, Dinov2ImageGPSModel):
        clean_loader = make_loader(training, gps_frame, args, device)
        train_loader = embedding_loader(
            model, (clean_loader, train_loader, train_loader), args, device, split="training"
        )
        del clean_loader
        val_loader = embedding_loader(model, (val_loader,), args, device, split="validation")
    if args.pair_batches:
        train_loader = paired_batches(train_loader, training, args)
    elif args.batch_grid_size_m is not None:
        train_loader = location_batches(train_loader, training, gps_frame, args)

    best_score = math.inf
    history = []
    checkpoint_path = output / "checkpoint.pt"
    for epoch in range(1, args.epochs + 1):
        train_metrics, _ = run_epoch(
            model, train_loader, gps_frame, device,
            heading_weight=args.heading_weight, supervised=True, optimizer=optimizer,
            pair_weight=args.pair_weight, zone_weight=args.zone_loss_weight,
        )
        val_metrics, val_predictions = run_epoch(
            model, val_loader, gps_frame, device,
            heading_weight=args.heading_weight, supervised=True, zone_weight=args.zone_loss_weight,
        )
        history.append({"epoch": epoch, "train": train_metrics, "validation": val_metrics})
        summary = (
            f"Epoch {epoch:02d}  train {train_metrics['loss']:.4f}  val {val_metrics['loss']:.4f}  "
            f"val GPS {format_gps_metrics(val_metrics, digits=1)}"
        )
        if "heading_mae_deg" in val_metrics:
            summary += f"  val heading {val_metrics['heading_mae_deg']:.1f}°"
        if "zone_accuracy" in val_metrics:
            summary += f"  val zone {val_metrics['zone_accuracy']:.1%}"
        print(summary, flush=True)
        if val_metrics[args.checkpoint_metric] < best_score:
            best_score = val_metrics[args.checkpoint_metric]
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "gps_frame": asdict(gps_frame),
                    "validation": val_metrics,
                    "validation_images": [sample.name for sample in validation],
                    "heading_weight": args.heading_weight,
                    "checkpoint_metric": args.checkpoint_metric,
                    "pair_batches": args.pair_batches,
                    "batch_grid_size_m": args.batch_grid_size_m,
                    "balance_location_cells": args.location_balance_exponent is not None,
                    "location_balance_exponent": args.location_balance_exponent,
                    "video_view_cap": args.video_view_cap,
                    "training_seed": args.training_seed,
                    "warm_start": str(args.warm_start) if args.warm_start else None,
                    "pair_weight": args.pair_weight,
                    "zone_loss_weight": args.zone_loss_weight,
                    "learning_rates": learning_rates,
                    "model_info": model_info,
                },
                checkpoint_path,
            )
            write_predictions(output / "validation_predictions.csv", val_predictions)
    return checkpoint_path, history


def evaluate_checkpoint(checkpoint_path, args, device, *, validation=False):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    gps_frame = GPSFrame(**checkpoint["gps_frame"])
    if validation:
        samples = read_manifest(args.train_manifest, require_heading=True, image_root=args.data_dir)
        if validation_images := checkpoint.get("validation_images"):
            by_name = {sample.name: sample for sample in samples}
            if missing := set(validation_images).difference(by_name):
                raise ValueError(f"The manifest is missing {len(missing)} saved validation images.")
            samples = [by_name[name] for name in validation_images]
        else:
            training, samples = split_training(samples, args.val_fraction, args.val_gap_seconds, args.seed)
            fitted = GPSFrame.fit(training)
            if not all(
                math.isclose(value, asdict(gps_frame)[key], abs_tol=1e-8, rel_tol=1e-9)
                for key, value in asdict(fitted).items()
            ):
                raise ValueError(
                    "The reconstructed split does not match the checkpoint GPS transform. "
                    "Use the original training manifest and split options."
                )
    else:
        samples = read_manifest(args.data_dir / "test.csv", require_heading=False)
    loader = make_loader(samples, gps_frame, args, device)
    model_info = checkpoint.get("model_info", {})
    model = (
        make_dinov2_model(
            config=model_info["backbone_config"],
            pooling=model_info.get("dino_pooling", "quadrants"),
            contiguous_pooling=model_info.get("contiguous_pooling", False),
            shared_residual=model_info.get("shared_residual", False),
            gps_correction=model_info.get("gps_correction", "none"),
            zone_grid=model_info.get("zone_grid"),
            zone_refiner_widths=model_info.get("zone_refiner_widths", (128,)),
            heading_gem=model_info.get("heading_gem", False),
            spatial_attention=model_info.get("spatial_attention", "none"),
        )
        if model_info.get("backbone") == "dinov2-small"
        else ImageGPSModel(pretrained=False)
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    if isinstance(model, Dinov2ImageGPSModel) and args.feature_cache_dir is not None:
        loader = embedding_loader(model, (loader,), args, device, split="validation" if validation else "test")
    metrics, predictions = run_epoch(
        model, loader, gps_frame, device,
        heading_weight=checkpoint.get("heading_weight", args.heading_weight) if validation else 0.0,
        supervised=validation, zone_weight=checkpoint.get("zone_loss_weight", args.zone_loss_weight),
    )
    return checkpoint, metrics, predictions


def positive_float(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive number")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--train-manifest", type=Path, help="override the labeled split, with images relative to --data-dir")
    parser.add_argument("--output", type=Path, default=Path("runs/image2gps"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=5190)
    parser.add_argument("--training-seed", type=int,
                        help="override model and location sampler RNG while keeping the split and cached views")
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--lr", type=positive_float, default=1e-3)
    parser.add_argument("--backbone", choices=("resnet18", "dinov2-small"), default="resnet18")
    parser.add_argument("--dino-pooling", choices=DINO_POOLING, default="quadrants",
                        help="DINOv2 features for GPS and heading")
    parser.add_argument("--shared-residual", action="store_true",
                        help="add a 256-wide residual block to the shared DINOv2 projection")
    parser.add_argument("--gps-correction", choices=DINO_GPS_CORRECTIONS, default="none",
                        help="add a GPS correction, including yaw-conditioned CLS + GeM fusion")
    parser.add_argument("--spatial-attention", choices=("none", "visual", "heading"), default="none",
                        help="add a correction that attends over a 4x4 DINOv2 feature grid")
    parser.add_argument("--warm-start", type=Path, help="start with existing DINOv2 model weights and a fresh optimizer")
    parser.add_argument("--heading-weight", type=float, default=1.0,
                        help="heading loss weight, or 0 for GPS-only training")
    parser.add_argument("--heading-gem", action="store_true",
                        help="add global GeM features to the DINOv2 heading head")
    parser.add_argument("--checkpoint-metric", choices=("loss", "location_mean_m"), default="loss")
    parser.add_argument("--zone-size-m", type=positive_float, help="local GPS grid cell width in meters")
    parser.add_argument("--zone-refiner-widths", type=int, nargs="+",
                        help="hidden widths for the zone GPS correction MLP (default: 128)")
    parser.add_argument("--zone-mode", choices=("hard", "soft"), default="hard",
                        help="anchor GPS to the top zone or use all zone probabilities in a continuous refinement")
    parser.add_argument("--zone-loss-weight", type=float, default=0.25,
                        help="zone cross-entropy weight, or 0 to disable zone supervision")
    parser.add_argument("--feature-cache-dir", type=Path, help="reuse frozen DINOv2 embeddings across runs")
    parser.add_argument("--reuse-training-cache", action="store_true",
                        help="draw fold embeddings from the original training pool in --data-dir")
    batching = parser.add_mutually_exclusive_group()
    batching.add_argument("--pair-batches", action="store_true", help="keep opposite-facing photos together in batches")
    batching.add_argument("--batch-grid-size-m", type=positive_float,
                          help="interleave training images from this local GPS grid")
    balance = parser.add_mutually_exclusive_group()
    balance.add_argument("--location-balance-exponent", type=float,
                         help="allocate interleaved draws by image count raised to this power (0 to 1)")
    balance.add_argument("--balance-location-cells", action="store_const", const=0.5,
                         dest="location_balance_exponent", help="use square-root cell weights")
    parser.add_argument("--video-view-cap", type=int,
                        help="limit video frames per recording, 2 m cell, and 30-degree heading bin each epoch")
    parser.add_argument("--pair-weight", type=float, default=0.0, help="weight on GPS consistency within each pair")
    parser.add_argument("--val-fraction", type=positive_float, default=0.2)
    parser.add_argument("--val-gap-seconds", type=float, default=5.0)
    tuning = parser.add_mutually_exclusive_group()
    tuning.add_argument("--fine-tune", action="store_true", help="train the final ResNet stage as well as the heads")
    tuning.add_argument("--fine-tune-layer3", action="store_true", help="train ResNet layer3 and layer4 as well as the heads")
    parser.add_argument("--evaluate", type=Path, metavar="CHECKPOINT", help="evaluate a saved checkpoint")
    parser.add_argument("--validation", action="store_true", help="with --evaluate, export the held-out validation fold")
    args = parser.parse_args()

    if args.reuse_training_cache and (
        args.train_manifest is None or args.feature_cache_dir is None
        or args.backbone != "dinov2-small" or args.evaluate
    ):
        parser.error("--reuse-training-cache requires DINOv2 training with --train-manifest and --feature-cache-dir")
    if args.train_manifest is None:
        args.train_manifest = args.data_dir / "train.csv"
    if args.dino_pooling != "quadrants" and args.backbone != "dinov2-small":
        parser.error("--dino-pooling requires --backbone dinov2-small")
    if args.heading_gem and (args.backbone != "dinov2-small" or args.dino_pooling == "quadrants"
                             or not args.heading_weight or args.evaluate):
        parser.error("--heading-gem requires supervised DINOv2 heading training with GeM pooling")
    if args.shared_residual and args.backbone != "dinov2-small":
        parser.error("--shared-residual requires --backbone dinov2-small")
    if args.gps_correction != "none" and args.backbone != "dinov2-small":
        parser.error("--gps-correction requires --backbone dinov2-small")
    if args.zone_size_m is not None and (args.backbone != "dinov2-small" or args.dino_pooling == "quadrants"
                                        or args.gps_correction != "none" or args.evaluate):
        parser.error("--zone-size-m requires DINOv2 training with GeM pooling and standard GPS features")
    if args.zone_mode == "soft" and args.zone_size_m is None:
        parser.error("--zone-mode soft requires --zone-size-m")
    if args.spatial_attention != "none" and (args.zone_mode != "soft" or args.dino_pooling != "gem-strips"):
        parser.error("--spatial-attention requires soft zones with gem-strips pooling")
    if args.spatial_attention == "heading" and args.heading_weight <= 0:
        parser.error("heading-conditioned spatial attention requires heading supervision")
    if args.warm_start is not None and (args.backbone != "dinov2-small" or args.evaluate):
        parser.error("--warm-start applies to DINOv2 training")
    if args.zone_refiner_widths is not None and (
        args.zone_size_m is None or any(width < 1 for width in args.zone_refiner_widths)
    ):
        parser.error("--zone-refiner-widths requires --zone-size-m and positive widths")
    if args.backbone == "dinov2-small" and (args.fine_tune or args.fine_tune_layer3):
        parser.error("ResNet fine-tuning options require --backbone resnet18")
    if args.validation and not args.evaluate:
        parser.error("--validation requires --evaluate")
    if not math.isfinite(args.heading_weight) or args.heading_weight < 0:
        parser.error("--heading-weight must be finite and nonnegative")
    if not math.isfinite(args.zone_loss_weight) or args.zone_loss_weight < 0:
        parser.error("--zone-loss-weight must be finite and nonnegative")
    if not args.evaluate and args.gps_correction in ("yaw", "strips-yaw", "strips-film", "fusion-film") and not args.heading_weight:
        parser.error("Yaw conditioning requires a positive --heading-weight")
    if not math.isfinite(args.pair_weight) or args.pair_weight < 0 or (args.pair_weight and not args.pair_batches):
        parser.error("--pair-weight must be finite and nonnegative. A positive weight requires --pair-batches.")
    if args.pair_batches and args.evaluate:
        parser.error("--pair-batches applies to training")
    if args.batch_grid_size_m is not None and args.evaluate:
        parser.error("--batch-grid-size-m applies to training")
    if args.location_balance_exponent is not None:
        if not 0 <= args.location_balance_exponent <= 1:
            parser.error("--location-balance-exponent must be between 0 and 1")
        if args.batch_grid_size_m is None or args.video_view_cap is not None:
            parser.error("location balancing requires --batch-grid-size-m and no video view cap")
    if args.video_view_cap is not None and (args.batch_grid_size_m is None or args.video_view_cap < 1):
        parser.error("--video-view-cap requires --batch-grid-size-m and a positive frame limit")
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        parser.error("epochs and batch size must be positive, and workers must be nonnegative")
    if args.val_fraction >= 1 or not math.isfinite(args.val_gap_seconds) or args.val_gap_seconds < 0:
        parser.error("validation fraction must be below 1 and gap must be finite and nonnegative")
    if args.device == "auto":
        args.device = "cpu"
        if torch.cuda.is_available():
            args.device = "cuda"
        elif torch.backends.mps.is_available():
            args.device = "mps"
    device = torch.device(args.device)
    if args.training_seed is None:
        args.training_seed = args.seed
    torch.manual_seed(args.training_seed)

    try:
        args.output.mkdir(parents=True, exist_ok=True)
        if any(args.output.iterdir()):
            raise ValueError(f"{args.output} is not empty. Choose a new --output directory.")
        checkpoint_path, history = (args.evaluate, []) if args.evaluate else fit(args, device, args.output)
        split = "validation" if args.validation else "test"
        checkpoint, metrics, predictions = evaluate_checkpoint(
            checkpoint_path, args, device, validation=args.validation
        )
        write_predictions(args.output / f"{split}_predictions.csv", predictions)
        report = {
            "best_epoch": checkpoint["epoch"],
            "checkpoint_metric": checkpoint.get("checkpoint_metric", "loss"),
            "heading_weight": checkpoint.get("heading_weight", args.heading_weight),
            "pair_batches": checkpoint.get("pair_batches", False),
            "batch_grid_size_m": checkpoint.get("batch_grid_size_m"),
            "balance_location_cells": checkpoint.get("balance_location_cells", False),
            "location_balance_exponent": checkpoint.get(
                "location_balance_exponent", 0.5 if checkpoint.get("balance_location_cells") else None,
            ),
            "video_view_cap": checkpoint.get("video_view_cap"),
            "training_seed": checkpoint.get("training_seed"),
            "warm_start": checkpoint.get("warm_start"),
            "pair_weight": checkpoint.get("pair_weight", 0.0),
            "zone_loss_weight": checkpoint.get("zone_loss_weight"),
            "validation": checkpoint["validation"],
            "history": history,
        }
        if "learning_rates" in checkpoint:
            report["learning_rates"] = checkpoint["learning_rates"]
        if "model_info" in checkpoint:
            report["model"] = {key: value for key, value in checkpoint["model_info"].items() if key != "backbone_config"}
        report[split] = metrics
        with (args.output / "metrics.json").open("w", encoding="utf-8") as output:
            json.dump(report, output, indent=2, allow_nan=False)
            output.write("\n")
        summary = (
            f"Selected epoch {checkpoint['epoch']}  {split} GPS {format_gps_metrics(metrics, digits=1)}  "
            f"train-origin baseline mean {metrics['origin_baseline_mean_m']:.1f} m"
        )
        if "heading_mae_deg" in metrics:
            summary += f"  heading MAE {metrics['heading_mae_deg']:.1f}°"
        print(summary)
        print(f"Results written to {args.output}")
    except (OSError, ValueError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
