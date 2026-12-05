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
from torch.utils.data import DataLoader, Dataset

from .data import GPSFrame, ImageGPSDataset, distance_m, read_manifest, split_training
from .model import DINO_POOLING, Dinov2ImageGPSModel, ImageGPSModel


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


class CachedEmbeddingDataset(Dataset):
    def __init__(self, targets, views):
        self.samples = [(target, views[name]) for name, target in targets.items()]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        target, embeddings = self.samples[index]
        view = torch.randint(len(embeddings), ()).item() if len(embeddings) > 1 else 0
        return {**target, "embedding": embeddings[view]}


def cache_embeddings(model, loaders, args, device, *, split):
    targets = {}
    views = {}
    model.eval()
    for index, loader in enumerate(loaders, start=1):
        for batch in loader:
            embeddings = model.encode(batch["image"].to(device)).cpu()
            for sample_index, name in enumerate(batch["name"]):
                if name not in targets:
                    targets[name] = {key: value[sample_index] for key, value in batch.items() if key != "image"}
                    views[name] = []
                views[name].append(embeddings[sample_index])
        print(f"Encoded {split} view {index}/{len(loaders)} ({len(loader.dataset)} images)", flush=True)

    training = split == "training"
    return DataLoader(
        CachedEmbeddingDataset(targets, views),
        batch_size=args.batch_size,
        shuffle=training,
        generator=torch.Generator().manual_seed(args.seed) if training else None,
    )


def run_epoch(model, loader, gps_frame, device, *, heading_weight, with_heading, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    predictions = []
    heading_errors = []
    origin_errors = []
    with torch.set_grad_enabled(training):
        for batch in loader:
            if training:
                optimizer.zero_grad(set_to_none=True)
            cached = "embedding" in batch
            inputs = batch["embedding" if cached else "image"].to(device, non_blocking=device.type == "cuda")
            predict = model.predict_embeddings if cached else model
            outputs = predict(inputs, include_heading=with_heading)
            if with_heading:
                positions = batch["position"].to(device)
                headings = batch["heading"].to(device)
                position_loss = F.smooth_l1_loss(outputs["position"], positions)
                heading_loss = F.mse_loss(outputs["heading"], headings)
                loss = position_loss + heading_weight * heading_loss
                total_loss += loss.detach().item() * len(inputs)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0, error_if_nonfinite=True)
                optimizer.step()
                continue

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
                predictions.append(row)
                origin_errors.append(distance_m(origin, gps))

    metrics = {}
    if with_heading:
        metrics["loss"] = total_loss / len(loader.dataset)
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
    return metrics, predictions


def write_predictions(path, rows):
    with path.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fit(args, device, output):
    samples = read_manifest(args.data_dir / "train.csv", require_heading=True)
    training, validation = split_training(samples, args.val_fraction, args.val_gap_seconds, args.seed)
    gps_frame = GPSFrame.fit(training)
    train_loader = make_loader(training, gps_frame, args, device, training=True)
    val_loader = make_loader(validation, gps_frame, args, device)
    model = (
        Dinov2ImageGPSModel(pooling=args.dino_pooling) if args.backbone == "dinov2-small"
        else ImageGPSModel(fine_tune=args.fine_tune, fine_tune_layer3=args.fine_tune_layer3)
    ).to(device)
    model_info = {
        "backbone": args.backbone,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "total_parameters": sum(p.numel() for p in model.parameters()),
    }
    if isinstance(model, Dinov2ImageGPSModel):
        model_info["backbone_config"] = model.backbone.config.to_dict()
        model_info["dino_pooling"] = model.pooling
        model_info["contiguous_pooling"] = model.contiguous_pooling
        model_info["training_views_per_image"] = 3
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
    print(
        "Learning rates " + ", ".join(f"{name} {rate:.1e}" for name, rate in learning_rates.items()),
        flush=True,
    )
    print(
        f"{model_info['backbone']}: {model_info['trainable_parameters']:,} of "
        f"{model_info['total_parameters']:,} parameters trainable",
        flush=True,
    )
    if isinstance(model, Dinov2ImageGPSModel):
        clean_loader = make_loader(training, gps_frame, args, device)
        train_loader = cache_embeddings(
            model, (clean_loader, train_loader, train_loader), args, device, split="training"
        )
        del clean_loader
        val_loader = cache_embeddings(model, (val_loader,), args, device, split="validation")

    best_loss = math.inf
    history = []
    checkpoint_path = output / "checkpoint.pt"
    for epoch in range(1, args.epochs + 1):
        train_metrics, _ = run_epoch(
            model, train_loader, gps_frame, device,
            heading_weight=args.heading_weight, with_heading=True, optimizer=optimizer,
        )
        val_metrics, val_predictions = run_epoch(
            model, val_loader, gps_frame, device,
            heading_weight=args.heading_weight, with_heading=True,
        )
        history.append({"epoch": epoch, "train": train_metrics, "validation": val_metrics})
        print(
            f"Epoch {epoch:02d}  train {train_metrics['loss']:.4f}  val {val_metrics['loss']:.4f}  "
            f"val GPS {val_metrics['location_mean_m']:.1f} m  "
            f"val heading {val_metrics['heading_mae_deg']:.1f}°",
            flush=True,
        )
        if val_metrics["loss"] < best_loss:
            best_loss = val_metrics["loss"]
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "gps_frame": asdict(gps_frame),
                    "validation": val_metrics,
                    "validation_images": [sample.name for sample in validation],
                    "heading_weight": args.heading_weight,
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
        samples = read_manifest(args.data_dir / "train.csv", require_heading=True)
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
        Dinov2ImageGPSModel(
            config=model_info["backbone_config"],
            pooling=model_info.get("dino_pooling", "quadrants"),
            contiguous_pooling=model_info.get("contiguous_pooling", False),
        )
        if model_info.get("backbone") == "dinov2-small"
        else ImageGPSModel(pretrained=False)
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    metrics, predictions = run_epoch(
        model, loader, gps_frame, device,
        heading_weight=checkpoint.get("heading_weight", args.heading_weight) if validation else 0.0,
        with_heading=validation,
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
    parser.add_argument("--output", type=Path, default=Path("runs/image2gps"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=5190)
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--lr", type=positive_float, default=1e-3)
    parser.add_argument("--backbone", choices=("resnet18", "dinov2-small"), default="resnet18")
    parser.add_argument("--dino-pooling", choices=DINO_POOLING, default="quadrants",
                        help="DINOv2 features for GPS and heading")
    parser.add_argument("--heading-weight", type=positive_float, default=1.0)
    parser.add_argument("--val-fraction", type=positive_float, default=0.2)
    parser.add_argument("--val-gap-seconds", type=float, default=5.0)
    tuning = parser.add_mutually_exclusive_group()
    tuning.add_argument("--fine-tune", action="store_true", help="train the final ResNet stage as well as the heads")
    tuning.add_argument("--fine-tune-layer3", action="store_true", help="train ResNet layer3 and layer4 as well as the heads")
    parser.add_argument("--evaluate", type=Path, metavar="CHECKPOINT", help="evaluate a saved checkpoint")
    parser.add_argument("--validation", action="store_true", help="with --evaluate, export the held-out validation fold")
    args = parser.parse_args()

    if args.dino_pooling != "quadrants" and args.backbone != "dinov2-small":
        parser.error("--dino-pooling requires --backbone dinov2-small")
    if args.backbone == "dinov2-small" and (args.fine_tune or args.fine_tune_layer3):
        parser.error("ResNet fine-tuning options require --backbone resnet18")
    if args.validation and not args.evaluate:
        parser.error("--validation requires --evaluate")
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
    torch.manual_seed(args.seed)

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
            f"Selected epoch {checkpoint['epoch']}  {split} GPS mean {metrics['location_mean_m']:.1f} m  "
            f"median {metrics['location_median_m']:.1f} m  "
            f"train-origin baseline mean {metrics['origin_baseline_mean_m']:.1f} m"
        )
        if args.validation:
            summary += f"  heading MAE {metrics['heading_mae_deg']:.1f}°"
        print(summary)
        print(f"Results written to {args.output}")
    except (OSError, ValueError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
