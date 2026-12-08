"""Compare neural-head sensitivity on held-out photos of shared landmarks."""

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np
import torch

from image2gps.data import GPSFrame, ImageTransform, distance_m, read_manifest, split_training
from scripts.visualize_model_evidence import angle_error, draw_image, image_canvas, perturbations, radians, save_figure
from submission.verify_submission import reference_model


def head_sensitivity(model, frame, sample, transform):
    canvas, bounds = image_canvas(sample, transform)
    images, cells = perturbations(canvas, bounds, transform)
    batches = [model(batch) for batch in images.split(8)]
    positions = torch.cat([batch["position"] for batch in batches])
    heading = radians(torch.cat([batch["heading"] for batch in batches]))
    gps_shift = torch.linalg.vector_norm(positions - positions[0], dim=1) * frame.scale_m
    yaw_shift = angle_error(heading, heading[0])
    maps = []
    for shifts in (gps_shift, yaw_shift):
        grid = np.full((7, 7), np.nan)
        for (row, col), value in zip(cells, shifts[1:].tolist()):
            grid[row, col] = value
        maps.append(grid)
    predicted_gps = frame.decode(positions[0].tolist())
    return {
        "name": sample.name, "canvas": canvas, "bounds": bounds, "maps": maps,
        "gps_error_m": distance_m(sample.gps, predicted_gps), "predicted_gps": predicted_gps,
        "recorded_heading_deg": math.degrees(math.atan2(*sample.heading)) % 360,
        "predicted_heading_deg": float(torch.rad2deg(heading[0])) % 360,
    }


def pair_statistics(a, b, pair):
    result = {"capture_separation_m": distance_m(a.gps, b.gps),
              "predicted_gps_separation_m": distance_m(pair[0]["predicted_gps"], pair[1]["predicted_gps"])}
    for mode in ("recorded", "predicted"):
        key = f"{mode}_heading_deg"
        delta = pair[0][key] - pair[1][key]
        result[f"{mode}_heading_separation_deg"] = abs((delta + 180) % 360 - 180)
    return result


def draw_pair(pair, title, output, filename, stats):
    fig, axes = plt.subplots(2, 3, figsize=(7.6, 6), layout="constrained")
    norms = [Normalize(0, max(5, math.ceil(max(np.nanmax(item["maps"][i]) for item in pair) / 5) * 5))
             for i in range(2)]
    labels = ("Held-out photograph", "GPS head", "Heading head")
    for row, item in enumerate(pair):
        for col, ax in enumerate(axes[row]):
            draw_image(ax, item["canvas"], item["bounds"])
            if row == 0:
                ax.set_title(labels[col], fontsize=11, fontweight="bold")
            if col == 0:
                ax.text(0.5, -0.048, f"{item['recorded_heading_deg']:.0f}° recorded · "
                        f"{item['predicted_heading_deg']:.0f}° predicted\n"
                        f"GPS head error {item['gps_error_m']:.1f} m", transform=ax.transAxes,
                        ha="center", va="top", fontsize=9)
            else:
                heat, norm = item["maps"][col - 1], norms[col - 1]
                ax.imshow(heat, cmap="inferno", norm=norm, interpolation="nearest", extent=(0, 224, 224, 0),
                          alpha=np.nan_to_num(0.10 + 0.74 * norm(heat)))
    for col, (norm, units) in enumerate(zip(norms, ("GPS shift (m)", "Heading shift (°)")), start=1):
        bar = fig.colorbar(ScalarMappable(norm=norm, cmap="inferno"), ax=axes[:, col].tolist(),
                           orientation="horizontal", fraction=0.045, pad=0.04, aspect=22)
        bar.set_label(units, fontsize=9)
        bar.ax.tick_params(labelsize=8)
    fig.suptitle(title, fontsize=16, fontweight="bold")
    fig.supxlabel(f"Heading separation {stats['recorded_heading_separation_deg']:.0f}° recorded, "
                  f"{stats['predicted_heading_separation_deg']:.0f}° predicted  ·  "
                  f"GPS predictions {stats['predicted_gps_separation_m']:.1f} m apart", fontsize=9)
    save_figure(fig, output, filename)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed-session-holdout"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=5190)
    parser.add_argument("--pair", nargs=4, action="append", metavar=("FIRST", "SECOND", "NAME", "TITLE"), required=True,
                        help="two zero-based validation indices, output filename stem, and figure title")
    args = parser.parse_args()
    torch.set_num_threads(4)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = reference_model(checkpoint)
    frame = GPSFrame(**checkpoint["gps_frame"])
    _, validation = split_training(read_manifest(args.data_dir / "train.csv", require_heading=True), 0.2, 5, args.seed)
    if [sample.name for sample in validation] != checkpoint["validation_images"]:
        raise ValueError("Validation split differs from the one saved at training time")
    transform = ImageTransform(augment=False)
    args.output.mkdir(parents=True, exist_ok=False)
    report = {}
    for first, second, name, title in args.pair:
        indices = (int(first), int(second))
        if not all(0 <= i < len(validation) for i in indices):
            parser.error("Invalid validation index in --pair")
        a, b = (validation[i] for i in indices)
        pair = [head_sensitivity(model, frame, sample, transform) for sample in (a, b)]
        stats = pair_statistics(a, b, pair)
        draw_pair(pair, title, args.output, name, stats)
        report[name] = {**stats, "rows": []}
        for index, item in zip(indices, pair):
            row = {key: value for key, value in item.items() if key not in ("canvas", "maps")}
            row["validation_index"] = index
            row["peak_tiles"] = [np.unravel_index(np.nanargmax(heat), heat.shape) for heat in item["maps"]]
            row["peak_tiles"] = [[int(row), int(col)] for row, col in row["peak_tiles"]]
            row["peak_shifts"] = [float(np.nanmax(heat)) for heat in item["maps"]]
            row["occlusion_grids"] = [[[(float(v) if np.isfinite(v) else None) for v in line] for line in heat]
                                      for heat in item["maps"]]
            report[name]["rows"].append(row)
            print(item["name"], row["peak_shifts"], flush=True)
    (args.output / "examples.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
