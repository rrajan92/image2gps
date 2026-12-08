"""Train and evaluate a heading-supervised residual retrieval embedding."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from image2gps.data import distance_m
from image2gps.pairs import opposite_view_pairs
from image2gps.retrieval import (
    best_view_per_anchor, descriptor, heading_scores, patch_reference_ids, patch_similarity, weighted_position,
)
from image2gps.train import write_predictions
from scripts.run_heading_retrieval import (
    add_retrieval_arguments, build_prototypes, cached_clean_views, cell, error_summary, image_anchor_ids,
    load_retrieval_data, retrieve_candidates, summarize,
)
from scripts.run_patch_reranking import patch_feature_model
from scripts.run_retrieval_positions import read_predictions


class RetrievalEmbedding(nn.Module):
    def __init__(self, feature_mean):
        super().__init__()
        self.register_buffer("feature_mean", feature_mean)
        width = feature_mean.numel()
        self.residual = nn.Sequential(nn.Linear(width, 128), nn.GELU(), nn.Linear(128, width))
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, features):
        residual = self.residual(F.normalize(features - self.feature_mean, dim=-1))
        # Limit the displacement to half the norm of the original descriptor.
        bounded = 0.5 * residual / residual.norm(dim=-1, keepdim=True).clamp_min(1)
        return F.normalize(features + bounded, dim=-1)


def pair_training_data(features, positions, epochs, seed):
    generator = torch.Generator().manual_seed(seed)
    positives, negatives, eligible = [], [], []
    for start in range(0, len(features), 256):
        end = min(start + 256, len(features))
        distance = torch.cdist(positions[start:end], positions)
        similarity = features[start:end] @ features.T
        nearby = distance <= 2.5
        row = torch.arange(end - start)
        nearby[row, start + row] = False
        has_neighbor = nearby.any(dim=1)
        eligible.append(has_neighbor)
        nearby[row, start + row] = ~has_neighbor
        positives.append(torch.multinomial(nearby.float(), epochs, replacement=True, generator=generator))
        local_scores = similarity.masked_fill((distance < 8) | (distance > 40), -torch.inf)
        far_scores = similarity.masked_fill(distance <= 40, -torch.inf)
        near = local_scores.topk(8, dim=1)
        far = far_scores.topk(16, dim=1)
        if not far.values.isfinite().all():
            raise ValueError("Each training image needs at least 16 negatives more than 40 m away")
        negatives.append(torch.cat((torch.where(near.values.isfinite(), near.indices, far.indices[:, 8:]),
                                    far.indices[:, :8]), dim=1))
    return torch.cat(positives), torch.cat(negatives), torch.cat(eligible).nonzero().flatten()


def train_embedding(features, positives, negatives, eligible, pairs, args, use_heading):
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    model = RetrievalEmbedding(features.mean(dim=0))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
    history = []
    for epoch in range(args.epochs):
        generic = eligible[torch.randperm(len(eligible), generator=generator)]
        order = torch.randint(len(pairs), (len(generic) // 3,), generator=generator)
        extra_anchors, extra_positives = pairs[order].T
        if not use_heading:
            extra_positives = positives[extra_anchors, epoch]
        anchors = torch.cat((generic, extra_anchors))
        targets = torch.cat((positives[generic, epoch], extra_positives))
        losses = []
        for batch in torch.randperm(len(anchors), generator=generator).split(96):
            indices = anchors[batch]
            refs = torch.cat((targets[batch, None], negatives[indices]), dim=1)
            query = model(features[indices])
            gallery = model(features[refs])
            logits = (query[:, None] * gallery).sum(dim=-1) / 0.07
            loss = F.cross_entropy(logits, torch.zeros(len(batch), dtype=torch.long))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(loss.item() * len(batch))
        history.append(sum(losses) / len(anchors))
        print(f"{'opposite-view' if use_heading else 'gps-only'} epoch {epoch + 1}: {history[-1]:.4f}", flush=True)
    return model.eval(), history


def evaluate(args, config, model, frame, train, val, test, features, embeddings):
    train_descriptors = descriptor(features, model.hidden_size)
    spatial = patch_feature_model(model)
    width = spatial.spatial_base_width
    train_spatial = cached_clean_views(spatial, train, frame, args, "training")
    if not torch.equal(train_spatial[:, :width], features):
        raise ValueError("The spatial and pooled training caches do not match")
    gallery_patches = F.normalize(train_spatial[:, width:].reshape(-1, 16, model.hidden_size), dim=-1)
    del train_spatial
    bank = build_prototypes(train, train_descriptors, frame, args.anchor_width_m, args.heading_bins)
    image_ids = image_anchor_ids(train, frame, args.anchor_width_m, args.heading_bins)
    image_headings = torch.tensor([sample.heading for sample in train], dtype=features.dtype)
    learned_banks = {name: build_prototypes(train, head(train_descriptors), frame, args.anchor_width_m, args.heading_bins)
                     for name, head in embeddings.items()}
    support = Counter(cell(frame.encode(sample.gps), 20 / frame.scale_m) for sample in train)
    summary, diagnostics = [], {}
    for split, samples in (("validation", val), ("test", test)):
        spatial_features = cached_clean_views(spatial, samples, frame, args, split)
        pooled = spatial_features[:, :width]
        baseline, heading, similarity, _, incumbent_ids, _ = retrieve_candidates(model, pooled, bank, args)
        query = descriptor(pooled, model.hidden_size)
        patches = F.normalize(spatial_features[:, width:].reshape(-1, 16, model.hidden_size), dim=-1)
        raw_anchor_scores = best_view_per_anchor(similarity, bank[0], len(bank[1]))
        candidates = {"incumbent": incumbent_ids}
        pairs = list(opposite_view_pairs(samples)) if split == "validation" else []
        diagnostics[split] = {"pair_cosine": {}}
        representations = {"incumbent": query, **{name: head(query) for name, head in embeddings.items()}}
        for name, representation in representations.items():
            if pairs:
                first, second = torch.tensor(pairs).T
                cosine = (representation[first] * representation[second]).sum(dim=-1).tolist()
                diagnostics[split]["pair_cosine"][name] = error_summary(cosine)
            if name in learned_banks:
                learned = learned_banks[name]
                anchor_scores = best_view_per_anchor(representation @ learned[2].T, learned[0], len(learned[1]))
                for mix in (0.25, 0.5, 1.0):
                    candidates[f"{name}-{mix:g}"] = raw_anchor_scores.lerp(anchor_scores, mix).topk(args.candidates, dim=1).indices
        saved = read_predictions(args.deployment_run / f"{split}_predictions.csv", samples)
        blend = torch.tensor([float(row["retrieval_weight"]) for row in saved], dtype=torch.float64)
        groups = defaultdict(list)
        for i, sample in enumerate(samples):
            groups[sample.recording.partition("/")[0] or split].append(i)
        for name, ids in candidates.items():
            refs = patch_reference_ids(query, heading, ids, image_ids, train_descriptors, image_headings,
                                       config["heading_weight"])
            local = torch.cat([patch_similarity(q, gallery_patches[r])
                               for q, r in zip(patches.split(32), refs.split(32))])
            scores = heading_scores(similarity, heading, bank, ids, config["heading_weight"]) + config["patch_weight"] * local
            points = bank[1][ids]
            location, _ = weighted_position(scores, points, args.temperature)
            positions = baseline.lerp(location, blend[:, None])
            rows, metrics = summarize(name, split, samples, positions, frame, support, pairs)
            if name == "incumbent" and any(distance_m(
                (float(old["predicted_latitude"]), float(old["predicted_longitude"])),
                (new["predicted_latitude"], new["predicted_longitude"]),
            ) > 0.01 for old, new in zip(saved, rows)):
                raise ValueError("Incumbent results differ from the exported submission")
            errors = [[distance_m(sample.gps, frame.decode(point)) for point in shortlist]
                      for sample, shortlist in zip(samples, points.tolist())]
            winners = [distances[i] for distances, i in zip(errors, scores.argmax(dim=1).tolist())]
            diagnostics[split][name] = {
                "shortlist_within_20m": sum(min(distances) <= 20 for distances in errors) / len(errors),
                "top_anchor_within_20m": sum(value <= 20 for value in winners) / len(winners),
                "sessions": {group: error_summary([rows[i]["error_m"] for i in members])
                             for group, members in groups.items()},
            }
            write_predictions(args.output / f"{split}_{name}.csv", rows)
            summary.extend(metrics)
            overall = next(row for row in metrics if row["metric"] == "gps_error_m" and row["group"] == "all")
            print(split, name, " / ".join(f"{overall[k]:.2f}" for k in ("mean", "p50", "p90")), flush=True)
    return summary, diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_retrieval_arguments(parser)
    parser.add_argument("--deployment-run", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    if args.epochs < 1 or args.output.exists():
        parser.error("--epochs must be positive and --output must be a new directory")
    torch.set_num_threads(4)
    config = json.loads((args.deployment_run / "metrics.json").read_text(encoding="utf-8"))["deployment_gate"]
    if not config.get("patch_weight"):
        parser.error("--deployment-run must identify the patch reranking submission")
    args.candidates, args.temperature = config["candidates"], config["temperature"]
    model, frame, train, val, test, features = load_retrieval_data(args)
    descriptors = descriptor(features, model.hidden_size)
    gps = torch.tensor([frame.encode(sample.gps) for sample in train], dtype=torch.float64) * frame.scale_m
    pairs = torch.tensor(list(opposite_view_pairs(train)), dtype=torch.long).reshape(-1, 2)
    if not len(pairs):
        raise ValueError("No opposite-facing training photo pairs")
    positives, negatives, eligible = pair_training_data(descriptors, gps, args.epochs, args.seed)
    print(f"Training on {len(eligible)} eligible images and {len(pairs)} opposite-facing pairs", flush=True)
    if not torch.isin(pairs, eligible).all():
        raise ValueError("Both images of each heading pair need nearby GPS positives for the control")
    args.output.mkdir(parents=True, exist_ok=False)
    embeddings, history = {}, {}
    for use_heading, name in ((False, "gps-only"), (True, "opposite-view")):
        embeddings[name], history[name] = train_embedding(
            descriptors, positives, negatives, eligible, torch.cat((pairs, pairs.flip(1))), args, use_heading,
        )
        torch.save(embeddings[name].state_dict(), args.output / f"{name}.pt")
    with torch.inference_mode():
        summary, diagnostics = evaluate(args, config, model, frame, train, val, test, features, embeddings)
    with (args.output / "summary.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    diagnostics["training"] = {"eligible_images": len(eligible), "opposite_view_pairs": len(pairs), "loss": history}
    (args.output / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
