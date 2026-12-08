"""Render occlusion sensitivity and patch matches for the exported retrieval model."""

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image, ImageFilter, ImageOps
import torch
from torch.nn import functional as F

from image2gps.data import ImageTransform, distance_m, read_manifest, split_training
from image2gps.pairs import opposite_view_pairs
from image2gps.retrieval import descriptor, heading_scores, patch_reference_ids, patch_similarity, visual_candidates
from scripts.run_heading_retrieval import add_retrieval_arguments, cached_clean_views
from scripts.run_patch_reranking import patch_feature_model
from scripts.run_retrieval_positions import read_predictions
from submission.export_submission import import_file
from submission.verify_submission import reference_model


def radians(heading):
    return torch.atan2(*heading.unbind(dim=-1))


def angle_error(a, b):
    delta = a - b
    return torch.rad2deg(torch.atan2(delta.sin(), delta.cos()).abs())


def image_canvas(sample, transform):
    with Image.open(sample.image) as source:
        rgb = ImageOps.exif_transpose(source).convert("RGB")
        fitted = ImageOps.contain(rgb, transform.size, Image.Resampling.BILINEAR)
        left, top = (transform.size[0] - fitted.width) // 2, (transform.size[1] - fitted.height) // 2
        return ImageOps.pad(rgb, transform.size, Image.Resampling.BILINEAR, color=transform.padding), (
            left, top, left + fitted.width, top + fitted.height,
        )


def retrieval_matches(model, embeddings, heads):
    layer = model.retrieval
    bank = (layer.anchor_ids, layer.locations, layer.prototypes, layer.reference_headings)
    similarity, _, ids, points = visual_candidates(embeddings, layer.hidden_size, bank, layer.candidates)
    yaw = F.normalize(heads["heading"], dim=1)
    scores = heading_scores(similarity, yaw, bank, ids, layer.heading_weight)
    query = descriptor(embeddings, layer.hidden_size)
    refs = patch_reference_ids(query, yaw, ids, layer.image_anchor_ids, layer.image_descriptors,
                               layer.image_headings, layer.heading_weight)
    patches = F.normalize(embeddings[:, 6 * layer.hidden_size:].reshape(len(embeddings), 16, layer.hidden_size), dim=2)
    local = torch.cat([patch_similarity(q, layer.image_patches[r]) for q, r in zip(patches.split(32), refs.split(32))])
    weights = ((scores + layer.patch_weight * local) / layer.temperature).softmax(dim=1)
    return points, refs, patches, local, weights


def choose_examples(model, embeddings, validation, saved):
    heads = model.predict_embeddings(embeddings)
    points, _, _, _, weights = retrieval_matches(model, embeddings, heads)
    frame = model.gps_frame
    errors = np.array([float(row["error_m"]) for row in saved])
    predicted_yaw = radians(heads["heading"])
    truth_yaw = radians(torch.tensor([sample.heading for sample in validation]))
    yaw_error = angle_error(predicted_yaw, truth_yaw).numpy()
    pairs = list(opposite_view_pairs(validation))
    good = min(pairs, key=lambda pair: sum(errors[i] + 0.30 * yaw_error[i] for i in pair))
    # Isolate a reranking failure where the shortlist still contains a nearby anchor.
    winner = weights.argmax(dim=1).tolist()
    anchor_errors = [[distance_m(sample.gps, frame.decode(point)) for point in candidates]
                     for sample, candidates in zip(validation, points.tolist())]
    failures = [i for i, row in enumerate(saved)
                if i not in good and min(anchor_errors[i]) <= 15 and anchor_errors[i][winner[i]] >= 30
                and float(row["retrieval_weight"]) >= 0.4 and errors[i] >= 35]
    if not failures:
        raise ValueError("No validation example meets the reranking failure criteria")
    failure = max(failures, key=lambda i: errors[i])
    return (*good, failure)


def perturbations(canvas, bounds, transform):
    tile = 32
    blurred = canvas.filter(ImageFilter.GaussianBlur(radius=10))
    taper = np.minimum(np.arange(1, tile + 1), np.arange(tile, 0, -1))
    alpha = np.minimum(taper[:, None], taper[None, :]).clip(0, 4) * 63.75
    mask = Image.fromarray(alpha.astype(np.uint8))
    images = [transform.to_tensor(canvas)]
    cells = []
    left, top, right, bottom = bounds
    for row in range(7):
        for col in range(7):
            x, y = col * tile, row * tile
            if x >= right or x + tile <= left or y >= bottom or y + tile <= top:
                continue
            box = x, y, x + tile, y + tile
            modified = canvas.copy()
            modified.paste(blurred.crop(box), box, mask)
            for padding in ((0, 0, left, 224), (right, 0, 224, 224),
                            (left, 0, right, top), (left, bottom, right, 224)):
                if padding[0] < padding[2] and padding[1] < padding[3]:
                    modified.paste(canvas.crop(padding), padding)
            images.append(transform.to_tensor(modified))
            cells.append((row, col))
    return torch.stack(images), cells


def analyze(model, sample, saved, transform):
    canvas, bounds = image_canvas(sample, transform)
    batch, cells = perturbations(canvas, bounds, transform)
    embeddings = torch.cat([model.encode(images) for images in batch.split(8)])
    heads = model.predict_embeddings(embeddings)
    final, blend = model.retrieval(embeddings, heads)
    frame = model.gps_frame
    expected = float(saved["predicted_latitude"]), float(saved["predicted_longitude"])
    decoded = frame.decode(final[0].tolist())
    if distance_m(decoded, expected) > 0.05 or abs(blend[0].item() - float(saved["retrieval_weight"])) > 0.001:
        raise ValueError(f"Clean inference differs from the saved prediction for {sample.name}")
    yaw = radians(heads["heading"])
    maps = []
    for values in ((heads["position"] - heads["position"][0]).norm(dim=1) * frame.scale_m,
                   angle_error(yaw, yaw[0]), (final - final[0]).norm(dim=1) * frame.scale_m):
        grid = np.full((7, 7), np.nan)
        for cell, value in zip(cells, values[1:].tolist()):
            grid[cell] = value
        maps.append(grid)
    points, refs, patches, local, weights = retrieval_matches(model, embeddings[:1], {k: v[:1] for k, v in heads.items()})
    anchors = [distance_m(sample.gps, frame.decode(point)) for point in points[0].tolist()]
    return dict(canvas=canvas, bounds=bounds, maps=maps, name=sample.name,
                predicted=decoded, gps_error=distance_m(sample.gps, decoded),
                neural_error=distance_m(sample.gps, frame.decode(heads["position"][0].tolist())),
                yaw=float(yaw[0].rad2deg()) % 360, true_yaw=math.degrees(math.atan2(*sample.heading)) % 360,
                blend=blend[0].item(), refs=refs[0].tolist(), patch=patches[0], patch_scores=local[0].tolist(),
                weights=weights[0].tolist(), anchor_errors=anchors)


def draw_image(ax, canvas, bounds):
    ax.imshow(canvas, extent=(0, 224, 224, 0))
    ax.set_xlim(bounds[0], bounds[2])
    ax.set_ylim(bounds[3], bounds[1])
    ax.set_axis_off()


def save_figure(fig, output, name):
    for ext in ("png", "pdf"):
        fig.savefig(output / f"{name}.{ext}", dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)


def plot_occlusion(items, output, name, title):
    fig, axes = plt.subplots(len(items), 4, figsize=(9.2, 3.6 if len(items) == 1 else 6.3),
                             squeeze=False, layout="constrained")
    titles = ("Held-out photo", "Neural GPS head", "Heading head", "Final GPS with retrieval")
    gps_max = math.ceil(max(np.nanmax(item["maps"][i]) for item in items for i in (0, 2)) / 5) * 5
    yaw_max = math.ceil(max(np.nanmax(item["maps"][1]) for item in items) / 5) * 5
    gps_norm, yaw_norm = Normalize(0, gps_max), Normalize(0, yaw_max)
    for row, item in enumerate(items):
        for col, ax in enumerate(axes[row]):
            draw_image(ax, item["canvas"], item["bounds"])
            if row == 0:
                ax.set_title(titles[col], fontsize=11, fontweight="bold")
            if col:
                heat = item["maps"][col - 1]
                norm = yaw_norm if col == 2 else gps_norm
                ax.imshow(heat, cmap="inferno", norm=norm, interpolation="nearest", extent=(0, 224, 224, 0),
                          alpha=np.nan_to_num(0.18 + 0.67 * norm(heat)))
            else:
                ax.text(0.5, -0.055, f"{item['true_yaw']:.0f}° recorded · {item['yaw']:.0f}° predicted\n"
                        f"Final GPS error {item['gps_error']:.1f} m", transform=ax.transAxes,
                        ha="center", va="top", fontsize=9)
    for col, norm, label in ((1, gps_norm, "GPS shift (m)"), (2, yaw_norm, "Heading shift (°)"),
                             (3, gps_norm, "GPS shift (m)")):
        bar = fig.colorbar(ScalarMappable(norm=norm, cmap="inferno"), ax=axes[:, col].tolist(),
                           orientation="horizontal", fraction=0.045, pad=0.04, aspect=22)
        bar.set_label(label, fontsize=9)
        bar.ax.tick_params(labelsize=8)
    fig.suptitle(title, fontsize=17, fontweight="bold")
    save_figure(fig, output, name)


def strongest_matches(query, reference):
    xy = torch.cartesian_prod(torch.arange(4).float(), torch.arange(4).float())
    local = query @ reference.T - 0.025 * torch.cdist(xy, xy, p=1)
    strengths, partners = local.max(dim=1)
    used, matches = set(), []
    for index in strengths.topk(8).indices.tolist():
        partner = int(partners[index])
        if partner not in used:
            matches.append((index, partner))
            used.add(partner)
        if len(matches) == 3:
            break
    return matches


def draw_patches(ax, indices):
    for patch, color in zip(indices, ("#51f5ee", "#ffe163", "#e6a4ff")):
        row, col = divmod(patch, 4)
        ax.add_patch(Rectangle((col * 56 + 2, row * 56 + 2), 52, 52, fill=False, lw=1.8, edgecolor=color))


def plot_matches(items, model, training, transform, output):
    fig, axes = plt.subplots(2, 4, figsize=(9.2, 6.1), layout="constrained")
    for row, item in enumerate(items):
        winner = max(range(len(item["weights"])), key=item["weights"].__getitem__)
        alternate = min((i for i in range(len(item["weights"])) if i != winner), key=item["anchor_errors"].__getitem__)
        for col, index in ((0, winner), (2, alternate)):
            ref_id = item["refs"][index]
            reference, bounds = image_canvas(training[ref_id], transform)
            matches = strongest_matches(item["patch"], model.retrieval.image_patches[ref_id])
            draw_image(axes[row, col], item["canvas"], item["bounds"])
            draw_image(axes[row, col + 1], reference, bounds)
            draw_patches(axes[row, col], [q for q, _ in matches])
            draw_patches(axes[row, col + 1], [r for _, r in matches])
            if row == 0:
                axes[row, col].set_title("Held-out query", fontsize=11, fontweight="bold")
                axes[row, col + 1].set_title("Top-ranked anchor" if col == 0 else "Closest other anchor",
                                             fontsize=11, fontweight="bold")
            if col == 0:
                axes[row, col].text(0.5, -0.045, f"Final GPS error {item['gps_error']:.1f} m", transform=axes[row, col].transAxes,
                                    ha="center", va="top", fontsize=9)
            weight = item["weights"][index]
            weight_text = "<0.1%" if weight < 0.001 else f"{weight:.1%}"
            axes[row, col + 1].text(0.5, -0.045,
                                    f"Anchor error {item['anchor_errors'][index]:.1f} m\n"
                                    f"Shortlist weight {weight_text}", transform=axes[row, col + 1].transAxes,
                                    ha="center", va="top", fontsize=9)
    fig.suptitle("Patch matches in a successful prediction and a failure", fontsize=16, fontweight="bold")
    save_figure(fig, output, "retrieval-patch-matches")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_retrieval_arguments(parser)
    parser.add_argument("--deployment-run", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    bundle = args.deployment_run / "bundle"
    model = import_file(bundle / "model.py", "_evidence_model").get_model()
    model.load_state_dict(torch.load(bundle / "model.pt", map_location="cpu", weights_only=True), strict=True)
    train, val = split_training(read_manifest(args.data_dir / "train.csv", require_heading=True), 0.2, 5, args.seed)
    if [sample.name for sample in val] != checkpoint["validation_images"] or len(train) != len(model.retrieval.image_headings):
        raise ValueError("Dataset split differs from the exported model")
    torch.testing.assert_close(torch.tensor([sample.heading for sample in train]), model.retrieval.image_headings)
    spatial = patch_feature_model(reference_model(checkpoint))
    features = cached_clean_views(spatial, val, model.gps_frame, args, "validation")
    saved = read_predictions(args.deployment_run / "validation_predictions.csv", val)
    indices = choose_examples(model, features, val, saved)
    transform = ImageTransform(augment=False)
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    for i in indices:
        print(f"Analyzing {val[i].name}", flush=True)
        results.append(analyze(model, val[i], saved[i], transform))
    plot_occlusion(results[:2], args.output, "opposite-view-occlusion", "Opposite views from one capture point")
    plot_occlusion(results[2:], args.output, "failure-occlusion", "Occlusion sensitivity for a localization failure")
    plot_matches((results[0], results[2]), model, train, transform, args.output)
    metadata = []
    for item in results:
        exported = {key: value for key, value in item.items() if key not in ("canvas", "patch", "maps")}
        exported["refs"] = [train[i].name for i in item["refs"]]
        exported["peak_occlusion_shifts"] = [float(np.nanmax(heat)) for heat in item["maps"]]
        exported["occlusion_grids"] = [[[(float(v) if np.isfinite(v) else None) for v in row] for row in heat]
                                       for heat in item["maps"]]
        metadata.append(exported)
    (args.output / "examples.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
