"""Train the two-head model or evaluate a checkpoint on location-only photos."""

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
from .model import ImageGPSModel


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


def run_epoch(model, loader, gps_frame, device, *, heading_weight, with_heading, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    predictions = []
    heading_errors = []
    origin_errors = []
    with torch.set_grad_enabled(training):
        for batch in loader:
            images = batch["image"].to(device, non_blocking=device.type == "cuda")
            if training:
                optimizer.zero_grad(set_to_none=True)
            outputs = model(images, include_heading=with_heading)
            if with_heading:
                positions = batch["position"].to(device)
                headings = batch["heading"].to(device)
                position_loss = F.smooth_l1_loss(outputs["position"], positions)
                heading_loss = F.mse_loss(outputs["heading"], headings)
                loss = position_loss + heading_weight * heading_loss
                total_loss += loss.detach().item() * len(images)
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0, error_if_nonfinite=True)
                optimizer.step()
                continue

            if with_heading:
                predicted = outputs["heading"]
                angle_delta = torch.atan2(predicted[:, 0], predicted[:, 1]) - torch.atan2(
                    headings[:, 0], headings[:, 1]
                )
                errors = torch.remainder(angle_delta + math.pi, 2 * math.pi) - math.pi
                heading_errors.extend(errors.abs().rad2deg().cpu().tolist())

            origin = (gps_frame.latitude, gps_frame.longitude)
            for name, position, gps in zip(
                batch["name"], outputs["position"].cpu().tolist(), batch["gps"].tolist()
            ):
                latitude, longitude = gps_frame.decode(position)
                predictions.append({
                    "image": name,
                    "predicted_latitude": latitude,
                    "predicted_longitude": longitude,
                    "latitude": gps[0],
                    "longitude": gps[1],
                    "error_m": distance_m((latitude, longitude), gps),
                })
                origin_errors.append(distance_m(origin, gps))

    metrics = {}
    if with_heading:
        metrics["loss"] = total_loss / len(loader.dataset)
    if predictions:
        distances = [row["error_m"] for row in predictions]
        metrics.update(
            location_mean_m=statistics.fmean(distances),
            location_median_m=statistics.median(distances),
            origin_baseline_mean_m=statistics.fmean(origin_errors),
        )
    if heading_errors:
        metrics["heading_mae_deg"] = statistics.fmean(heading_errors)
    return metrics, predictions


def fit(args, device, output):
    samples = read_manifest(args.data_dir / "train.csv", require_heading=True)
    training, validation = split_training(samples, args.val_fraction, args.val_gap_seconds, args.seed)
    gps_frame = GPSFrame.fit(training)
    train_loader = make_loader(training, gps_frame, args, device, training=True)
    val_loader = make_loader(validation, gps_frame, args, device)
    model = ImageGPSModel(fine_tune=args.fine_tune).to(device)
    heads = [
        parameter
        for name, parameter in model.named_parameters()
        if not name.startswith("backbone.") and parameter.requires_grad
    ]
    parameter_groups = [{"params": heads}]
    if args.fine_tune:
        parameter_groups.append({"params": model.backbone.layer4.parameters(), "lr": args.lr * 0.1})
    optimizer = torch.optim.AdamW(parameter_groups, lr=args.lr, weight_decay=1e-3)

    print(
        f"Device {device}, {len(training)} training and {len(validation)} validation images, "
        f"GPS scale {gps_frame.scale_m:.2f} m",
        flush=True,
    )
    best_loss = math.inf
    history = []
    checkpoint_path = output / "checkpoint.pt"
    for epoch in range(1, args.epochs + 1):
        train_metrics, _ = run_epoch(
            model, train_loader, gps_frame, device,
            heading_weight=args.heading_weight, with_heading=True, optimizer=optimizer,
        )
        val_metrics, _ = run_epoch(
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
                },
                checkpoint_path,
            )
    return checkpoint_path, history


def evaluate_checkpoint(checkpoint_path, args, device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    gps_frame = GPSFrame(**checkpoint["gps_frame"])
    test = read_manifest(args.data_dir / "test.csv", require_heading=False)
    test_loader = make_loader(test, gps_frame, args, device)
    model = ImageGPSModel(pretrained=False).to(device)
    model.load_state_dict(checkpoint["model"])
    metrics, predictions = run_epoch(
        model, test_loader, gps_frame, device, heading_weight=0.0, with_heading=False,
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
    parser.add_argument("--heading-weight", type=positive_float, default=1.0)
    parser.add_argument("--val-fraction", type=positive_float, default=0.2)
    parser.add_argument("--val-gap-seconds", type=float, default=5.0)
    parser.add_argument("--fine-tune", action="store_true", help="train the final ResNet block as well as the heads")
    parser.add_argument("--evaluate", type=Path, metavar="CHECKPOINT", help="evaluate a saved model on test.csv")
    args = parser.parse_args()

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
        checkpoint, test_metrics, predictions = evaluate_checkpoint(checkpoint_path, args, device)
        with (args.output / "test_predictions.csv").open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=list(predictions[0]))
            writer.writeheader()
            writer.writerows(predictions)
        with (args.output / "metrics.json").open("w", encoding="utf-8") as output:
            json.dump(
                {
                    "best_epoch": checkpoint["epoch"],
                    "validation": checkpoint["validation"],
                    "test": test_metrics,
                    "history": history,
                },
                output, indent=2, allow_nan=False,
            )
            output.write("\n")
        print(
            f"Selected epoch {checkpoint['epoch']}  test GPS mean {test_metrics['location_mean_m']:.1f} m  "
            f"median {test_metrics['location_median_m']:.1f} m  "
            f"train-origin baseline mean {test_metrics['origin_baseline_mean_m']:.1f} m"
        )
        print(f"Results written to {args.output}")
    except (OSError, ValueError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
