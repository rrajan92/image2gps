"""Test patch bearings and same-location consistency with a fixed DINOv2 checkpoint."""

import argparse
from collections import Counter, defaultdict
import csv
from itertools import combinations, product
import json
import math
from pathlib import Path, PurePosixPath

import torch
from torch import nn
from torch.nn import functional as F

from image2gps.data import GPSFrame, distance_m, read_manifest, split_training
from image2gps.location_batches import InterleavedLocationBatchSampler
from image2gps.train import write_predictions
from scripts.run_heading_retrieval import add_retrieval_arguments, cached_clean_views, cell, error_summary, summarize
from scripts.run_patch_reranking import patch_feature_model
from scripts.run_retrieval_positions import read_predictions
from submission.verify_submission import reference_model


def turning_pairs(samples):
    attempts = defaultdict(list)
    for index, sample in enumerate(samples):
        if sample.heading is not None and PurePosixPath(sample.recording).name.startswith("attempt_"):
            attempts[sample.recording].append(index)
    limits = math.cos(math.radians(60)), math.cos(math.radians(30))
    pairs = []
    for attempt in attempts.values():
        for i, j in combinations(attempt, 2):
            a, b = samples[i], samples[j]
            agreement = math.fsum(x * y for x, y in zip(a.heading, b.heading))
            if limits[0] <= agreement <= limits[1] and distance_m(a.gps, b.gps) <= 1:
                pairs.append((i, j))
    return pairs


class BearingGPSCorrection(nn.Module):
    def __init__(self, hidden_size, zones, use_bearing):
        super().__init__()
        self.use_bearing = use_bearing
        axis = (torch.arange(4, dtype=torch.float32) + 0.5) / 2 - 1
        y, x = torch.cartesian_prod(axis, axis).T
        rays = torch.atan(x * math.tan(math.radians(30)))
        self.register_buffer("locations", torch.stack((x, y), dim=-1))
        self.register_buffer("rays", torch.stack((rays.sin(), rays.cos()), dim=-1))
        self.visual = nn.Sequential(nn.Linear(hidden_size, 64), nn.LayerNorm(64), nn.GELU())
        self.spatial = nn.Sequential(nn.Linear(68, 64), nn.GELU())
        self.attention = nn.Linear(64, 1)
        self.offset = nn.Sequential(nn.Linear(64 + zones, 64), nn.GELU(), nn.Linear(64, 2))
        nn.init.zeros_(self.offset[-1].weight)
        nn.init.zeros_(self.offset[-1].bias)

    def patch_angles(self, yaw):
        if not self.use_bearing:
            return self.rays.expand(len(yaw), -1, -1)
        sine, cosine = F.normalize(yaw, dim=-1).unbind(dim=-1)
        ray_sin, ray_cos = self.rays.T
        return torch.stack((sine[:, None] * ray_cos + cosine[:, None] * ray_sin,
                            cosine[:, None] * ray_cos - sine[:, None] * ray_sin), dim=-1)

    def forward(self, patches, zones, yaw):
        angles = self.patch_angles(yaw)
        spatial = torch.cat((self.visual(patches), self.locations.expand(len(patches), -1, -1), angles), dim=-1)
        features = self.spatial(spatial)
        pooled = (self.attention(features).softmax(dim=1) * features).sum(dim=1)
        return self.offset(torch.cat((pooled, zones), dim=-1))


@torch.no_grad()
def prepare(model, features):
    heads = [model.predict_embeddings(batch) for batch in features.split(256)]
    patches = features[:, model.spatial_base_width:].reshape(len(features), 16, model.hidden_size)
    return (patches, torch.cat([head["zone_logits"] for head in heads]).softmax(dim=-1),
            torch.cat([head["heading"] for head in heads]), torch.cat([head["position"] for head in heads]))


def fit(args, model, training, train_views, train_pairs, frame, bearing, pair_weight):
    torch.manual_seed(args.fit_seed)
    generator = torch.Generator().manual_seed(args.fit_seed)
    head = BearingGPSCorrection(model.hidden_size, len(model.zone_cells), bearing)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.001)
    sampler = InterleavedLocationBatchSampler(training, frame, 20, 96, args.fit_seed, balance_exponent=0.5)
    targets = torch.tensor([frame.encode(sample.gps) for sample in training], dtype=torch.float32)
    name = f"{'bearing' if bearing else 'image-position'}-{'paired' if pair_weight else 'unpaired'}"
    history = []
    for epoch in range(args.epochs):
        gps_losses, pair_losses = [], []
        pair_order = torch.randperm(len(train_pairs), generator=generator)
        scheduled = iter(pair_order.split(8))
        for indices in sampler:
            pair_indices = next(scheduled, None)
            if pair_indices is None:
                scheduled = iter(torch.randperm(len(train_pairs), generator=generator).split(8))
                pair_indices = next(scheduled)
            endpoints = train_pairs[pair_indices].flatten()
            indices = torch.cat((torch.tensor(indices), endpoints))
            views = torch.randint(len(train_views[0]), (len(indices),), generator=generator)
            patches, zones, heading, original = (item[views, indices] for item in train_views)
            position = original + head(patches, zones, heading)
            gps_loss = F.smooth_l1_loss(position, targets[indices])
            # Preserve the known zero-displacement target across same-attempt camera turns.
            first, second = position[-len(endpoints):].reshape(-1, 2, 2).unbind(dim=1)
            pair_loss = F.smooth_l1_loss(first, second)
            optimizer.zero_grad(set_to_none=True)
            (gps_loss + pair_weight * pair_loss).backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), max_norm=5, error_if_nonfinite=True)
            optimizer.step()
            gps_losses.append(gps_loss.item())
            pair_losses.append(pair_loss.item())
        history.append({"gps": sum(gps_losses) / len(gps_losses), "pair": sum(pair_losses) / len(pair_losses)})
        print(f"{name} epoch {epoch + 1}: {history[-1]}", flush=True)
    return name, head.eval(), history


@torch.no_grad()
def evaluate(args, split, samples, features, heads, frame, support):
    patches, zones, yaw, neural = features
    recorded = None
    if split == "validation":
        recorded = torch.tensor([sample.heading for sample in samples], dtype=yaw.dtype)
    saved = read_predictions(args.deployment_run / f"{split}_predictions.csv", samples)
    deployed = torch.tensor([frame.encode((float(row["predicted_latitude"]), float(row["predicted_longitude"])))
                             for row in saved], dtype=torch.float64)
    gate = torch.tensor([float(row["retrieval_weight"]) for row in saved], dtype=torch.float64)
    saved_neural = read_predictions(args.checkpoint.parent / f"{split}_predictions.csv", samples)
    if any(distance_m(frame.decode(position), (float(row["predicted_latitude"]), float(row["predicted_longitude"]))) > 0.02
           for position, row in zip(neural.tolist(), saved_neural)):
        raise ValueError(f"Original neural-head predictions did not reproduce the saved {split} results")
    corrections = {"incumbent": torch.zeros_like(neural)}
    for name, head in heads.items():
        corrections[name] = head(patches, zones, yaw)
        if head.use_bearing and recorded is not None:
            corrections[f"{name}-oracle"] = head(patches, zones, recorded)
    pairs = turning_pairs(samples)
    groups = defaultdict(list)
    for i, sample in enumerate(samples):
        groups[sample.recording.partition("/")[0] or split].append(i)
    summary, diagnostics = [], {}
    for name, correction in corrections.items():
        # The original retrieval position and its blend weight remain fixed.
        for stage, positions in (("neural", neural + correction),
                                 ("with-retrieval", deployed + (1 - gate[:, None]) * correction.double())):
            rows, metrics = summarize(name, split, samples, positions, frame, support, [])
            for metric in metrics:
                metric["stage"] = stage
            if pairs:
                coords = [(row["predicted_latitude"], row["predicted_longitude"]) for row in rows]
                gaps = [distance_m(coords[i], coords[j]) for i, j in pairs]
                metrics.append({"variant": name, "split": split, "metric": "turning_view_gap_m", "group": "all",
                                **error_summary(gaps), "stage": stage})
            summary.extend(metrics)
            diagnostics[f"{stage}/{name}"] = {group: error_summary([rows[i]["error_m"] for i in members])
                                               for group, members in groups.items()}
            write_predictions(args.output / f"{split}_{stage}_{name}.csv", rows)
            overall = next(row for row in metrics if row["metric"] == "gps_error_m" and row["group"] == "all")
            print(split, stage, name, " / ".join(f"{overall[key]:.2f}" for key in ("mean", "p50", "p90")), flush=True)
    return summary, {"turning_pairs": len(pairs), "sessions": diagnostics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_retrieval_arguments(parser)
    parser.add_argument("--deployment-run", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--fit-seed", type=int, default=5190)
    parser.add_argument("--pair-weight", type=float, default=0.25)
    args = parser.parse_args()
    if args.epochs < 1 or not math.isfinite(args.pair_weight) or args.pair_weight <= 0 or args.output.exists():
        parser.error("Use a positive epoch count and pair weight, and a new output directory")
    torch.set_num_threads(4)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    frame = GPSFrame(**checkpoint["gps_frame"])
    model = patch_feature_model(reference_model(checkpoint))
    train, val = split_training(read_manifest(args.data_dir / "train.csv", require_heading=True), 0.2, 5, args.seed)
    if [sample.name for sample in val] != checkpoint["validation_images"]:
        raise ValueError("Validation split differs from the original model")
    test = read_manifest(args.data_dir / "test.csv", require_heading=False)
    cached = cached_clean_views(model, train, frame, args, "training", all_views=True)
    views = tuple(torch.stack(items) for items in zip(*(prepare(model, features) for features in cached)))
    del cached
    pairs = turning_pairs(train)
    if not pairs or not turning_pairs(val):
        raise ValueError("Training and validation need same-location camera turns")
    print(f"Training pairs: {len(pairs)}; validation pairs: {len(turning_pairs(val))}", flush=True)
    train_pairs = torch.tensor(pairs, dtype=torch.long)
    args.output.mkdir(parents=True, exist_ok=False)
    heads, history = {}, {}
    for bearing, pair_weight in product((False, True), (0, args.pair_weight)):
        name, head, history_for_run = fit(args, model, train, views, train_pairs, frame, bearing, pair_weight)
        heads[name], history[name] = head, history_for_run
        torch.save({"head": head.state_dict(), "bearing": bearing, "pair_weight": pair_weight,
                    "source_checkpoint": str(args.checkpoint)}, args.output / f"{name}.pt")
    support = Counter(cell(frame.encode(sample.gps), 20 / frame.scale_m) for sample in train)
    summary, diagnostics = [], {"training_pairs": len(pairs), "fit_seed": args.fit_seed,
                                "history": history, "parameters": sum(p.numel() for p in heads[name].parameters())}
    for split, samples in (("validation", val), ("test", test)):
        features = prepare(model, cached_clean_views(model, samples, frame, args, split))
        metrics, diagnostics[split] = evaluate(args, split, samples, features, heads, frame, support)
        summary.extend(metrics)
    with (args.output / "summary.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    (args.output / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
