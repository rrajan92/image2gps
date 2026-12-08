"""Test recorded yaw and a learned pairwise yaw verifier on the deployed shortlist."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from image2gps.data import GPSFrame, distance_m, read_manifest, split_training
from image2gps.retrieval import descriptor, heading_scores, patch_reference_ids, patch_similarity, visual_candidates, weighted_position
from image2gps.train import write_predictions
from scripts.run_bearing_gps_ablation import prepare, turning_pairs
from scripts.run_heading_retrieval import (
    add_retrieval_arguments, build_prototypes, cached_clean_views, cell, error_summary, image_anchor_ids, summarize,
)
from scripts.run_patch_reranking import patch_feature_model
from scripts.run_retrieval_positions import read_predictions
from submission.verify_submission import reference_model


def yaw_add(first, second):
    a, b = first.unbind(dim=-1)
    c, d = second.unbind(dim=-1)
    return torch.stack((a * d + b * c, b * d - a * c), dim=-1)


def yaw_difference(query, reference):
    return yaw_add(query, reference * reference.new_tensor([-1, 1]))


class RelativeYawVerifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(16 * 16, 96), nn.LayerNorm(96), nn.GELU(),
                                    nn.Linear(96, 64), nn.GELU(), nn.Linear(64, 3))

    def forward(self, correlations):
        outputs = self.layers(correlations.flatten(-2))
        return outputs[..., 0], outputs[..., 1:]


def fit_pairs(samples, frame, features, headings):
    locations = torch.tensor([frame.encode(s.gps) for s in samples], dtype=torch.float64) * frame.scale_m
    recordings = {}
    group = torch.tensor([recordings.setdefault(sample.recording, len(recordings)) for sample in samples])
    still = torch.tensor([i for i, sample in enumerate(samples) if not sample.is_video_frame])
    pair_list = turning_pairs(samples)
    positive = set(pair_list) | {(j, i) for i, j in pair_list}
    for indices in still.split(128):
        distance = torch.cdist(locations[indices], locations)
        similar = features[indices] @ features.T
        agreement = headings[indices] @ headings.T
        eligible = (distance <= 3) & (agreement >= 0.65) & (group[indices, None] != group)
        scores = similar.masked_fill(~eligible, -torch.inf).topk(2, dim=1)
        positive.update((i, j) for i, refs, values in zip(indices.tolist(), scores.indices.tolist(), scores.values)
                        for j, score in zip(refs, values) if torch.isfinite(score))
    positive = torch.tensor(sorted(positive), dtype=torch.long)
    if not len(positive):
        raise ValueError("No training pairs for relative yaw")
    hard = torch.full((len(samples), 8), -1, dtype=torch.long)
    for indices in positive[:, 0].unique().split(128):
        distance = torch.cdist(locations[indices], locations)
        similar = features[indices] @ features.T
        agreement = headings[indices] @ headings.T
        scores = (similar + 0.05 * agreement).masked_fill((distance < 12) | (distance > 100), -torch.inf)
        closest = scores.topk(8, dim=1)
        if not closest.values.isfinite().all():
            far = similar.masked_fill(distance < 12, -torch.inf).topk(8, dim=1)
            if not far.values.isfinite().all():
                raise ValueError("Each query needs eight visually similar negatives at least 12 m away")
            hard[indices] = torch.where(closest.values.isfinite().all(dim=1, keepdim=True), closest.indices, far.indices)
        else:
            hard[indices] = closest.indices
    return positive, hard


def train_verifier(args, samples, frame, descriptors, headings, patches):
    positives, negatives = fit_pairs(samples, frame, descriptors, headings)
    torch.manual_seed(args.fit_seed)
    generator = torch.Generator().manual_seed(args.fit_seed)
    verifier = RelativeYawVerifier()
    optimizer = torch.optim.AdamW(verifier.parameters(), lr=0.001, weight_decay=0.001)
    history = []
    for epoch in range(args.epochs):
        losses = []
        for rows in torch.randperm(len(positives), generator=generator).split(128):
            query, ref = positives[rows].T
            negative = negatives[query, torch.randint(negatives.shape[1], (len(query),), generator=generator)]
            same = patches[query] @ patches[ref].transpose(-1, -2)
            different = patches[query] @ patches[negative].transpose(-1, -2)
            logits, delta = verifier(torch.cat((same, different)))
            match_loss = F.binary_cross_entropy_with_logits(logits, torch.cat((torch.ones_like(query), torch.zeros_like(query))).float())
            target = yaw_difference(headings[query], headings[ref])
            yaw_loss = F.mse_loss(delta[:len(query)], target)
            loss = match_loss + yaw_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append([match_loss.item(), yaw_loss.item()])
        history.append([sum(values) / len(values) for values in zip(*losses)])
        print(f"Verifier epoch {epoch + 1}: match {history[-1][0]:.3f}, yaw {history[-1][1]:.3f}", flush=True)
    return verifier.eval(), {"positive_pairs": len(positives), "loss": history}


class RetrievalFold:
    def __init__(self, args, config, model, bank, frame, gallery, samples, split):
        self.args, self.config, self.bank, self.frame = args, config, bank, frame
        self.gallery, self.samples, self.split = gallery, samples, split
        features = cached_clean_views(model, samples, frame, args, split)
        patches, _, yaw, neural = prepare(model, features)
        self.patches, self.yaw, self.neural = F.normalize(patches, dim=-1), F.normalize(yaw, dim=-1), neural.double()
        self.query = descriptor(features, model.hidden_size)
        self.similarity, _, self.ids, self.points = visual_candidates(features, model.hidden_size, bank, args.candidates)
        self.saved = read_predictions(args.deployment_run / f"{split}_predictions.csv", samples)
        self.gate = torch.tensor([float(row["retrieval_weight"]) for row in self.saved], dtype=torch.float64)
        self.pairs = turning_pairs(samples)
        self.candidate_errors = [[distance_m(sample.gps, frame.decode(point)) for point in shortlist]
                                 for sample, shortlist in zip(samples, self.points.tolist())]
        self.summary, self.diagnostics = [], {}

    def base_scores(self, yaw, yaw_weight):
        image_ids, descriptors, headings, patches = self.gallery
        refs = patch_reference_ids(self.query, yaw, self.ids, image_ids, descriptors, headings, yaw_weight)
        local = torch.cat([patch_similarity(q, patches[r]) for q, r in zip(self.patches.split(32), refs.split(32))])
        scores = heading_scores(self.similarity, yaw, self.bank, self.ids, yaw_weight) + self.config["patch_weight"] * local
        return scores, refs

    def record_scores(self, name, scores, support):
        location, _ = weighted_position(scores, self.points, self.args.temperature)
        position = self.neural.lerp(location, self.gate[:, None])
        rows, metrics = summarize(name, self.split, self.samples, position, self.frame, support, [])
        if name == "incumbent" and any(distance_m(
            (float(old["predicted_latitude"]), float(old["predicted_longitude"])),
            (new["predicted_latitude"], new["predicted_longitude"]),
        ) > 0.02 for old, new in zip(self.saved, rows)):
            raise ValueError("Incumbent run did not reproduce the exported predictions")
        if self.pairs:
            coords = [(row["predicted_latitude"], row["predicted_longitude"]) for row in rows]
            gaps = [distance_m(coords[a], coords[b]) for a, b in self.pairs]
            metrics.append({"variant": name, "split": self.split, "metric": "turning_view_gap_m", "group": "all",
                            **error_summary(gaps)})
        top_errors = [errors[i] for errors, i in zip(self.candidate_errors, scores.argmax(dim=1).tolist())]
        self.diagnostics[name] = {"top_anchor_within_20m": sum(error <= 20 for error in top_errors) / len(top_errors)}
        self.summary.extend(metrics)
        overall = next(row for row in metrics if row["metric"] == "gps_error_m" and row["group"] == "all")
        print(self.split, name, " / ".join(f"{overall[k]:.2f}" for k in ("mean", "p50", "p90")), flush=True)
        write_predictions(self.args.output / f"{self.split}_{name}.csv", rows)

    def check_relative_yaw(self, verifier):
        if not self.pairs:
            return
        q, r = torch.tensor(self.pairs).T
        headings = torch.tensor([sample.heading for sample in self.samples], dtype=self.yaw.dtype)
        target = yaw_difference(headings[q], headings[r])
        prob, delta = verifier(self.patches[q] @ self.patches[r].transpose(-1, -2))
        comparisons = {"verifier": F.normalize(delta, dim=-1), "independent_heads": yaw_difference(self.yaw[q], self.yaw[r])}
        self.diagnostics["relative_yaw_error_deg"] = {
            name: error_summary(torch.rad2deg((prediction * target).sum(dim=-1).clamp(-1, 1).acos()).tolist())
            for name, prediction in comparisons.items()
        }
        self.diagnostics["turning_pair_match_probability"] = error_summary(prob.sigmoid().tolist())

    def check_gallery_yaw(self, training, refs, implied):
        if not self.pairs:
            return
        observed = torch.tensor([sample.heading for sample in self.samples], dtype=self.yaw.dtype)
        # A reference can have a reliable relative yaw even if the independent yaw head is wrong.
        # Assess only shortlist references close enough to be plausible views of the query site.
        valid = torch.tensor([[distance_m(sample.gps, training[i].gps) <= 5 for i in row]
                              for sample, row in zip(self.samples, refs.tolist())])
        if valid.any():
            self.diagnostics["yaw_on_references_within_5m_deg"] = {
                name: error_summary(torch.rad2deg((yaw * observed[:, None]).sum(dim=-1)[valid]
                                                  .clamp(-1, 1).acos()).tolist())
                for name, yaw in (("verifier_implied", implied), ("independent_head", self.yaw[:, None].expand_as(implied)))
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_retrieval_arguments(parser)
    parser.add_argument("--deployment-run", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--fit-seed", type=int, default=5190)
    args = parser.parse_args()
    if args.epochs < 1 or args.output.exists():
        parser.error("Use a positive epoch count and a new output directory")
    torch.set_num_threads(4)
    config = json.loads((args.deployment_run / "metrics.json").read_text(encoding="utf-8"))["deployment_gate"]
    args.candidates, args.temperature = config["candidates"], config["temperature"]
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = patch_feature_model(reference_model(checkpoint))
    frame = GPSFrame(**checkpoint["gps_frame"])
    train, val = split_training(read_manifest(args.data_dir / "train.csv", require_heading=True), 0.2, 5, args.seed)
    if [s.name for s in val] != checkpoint["validation_images"]:
        raise ValueError("Validation split does not match the checkpoint")
    test = read_manifest(args.data_dir / "test.csv", require_heading=False)
    features = cached_clean_views(model, train, frame, args, "training")
    descriptors = descriptor(features, model.hidden_size)
    patches = F.normalize(features[:, model.spatial_base_width:].reshape(len(train), 16, model.hidden_size), dim=-1)
    train_yaw = torch.tensor([sample.heading for sample in train], dtype=features.dtype)
    bank = build_prototypes(train, descriptors, frame, args.anchor_width_m, args.heading_bins)
    gallery = image_anchor_ids(train, frame, args.anchor_width_m, args.heading_bins), descriptors, train_yaw, patches
    support = Counter(cell(frame.encode(sample.gps), 20 / frame.scale_m) for sample in train)
    args.output.mkdir(parents=True, exist_ok=False)
    folds = []
    with torch.no_grad():
        for split, samples in (("validation", val), ("test", test)):
            fold = RetrievalFold(args, config, model, bank, frame, gallery, samples, split)
            scores, refs = fold.base_scores(fold.yaw, config["heading_weight"])
            fold.record_scores("incumbent", scores, support)
            fold.record_scores("visual-only", fold.base_scores(fold.yaw, 0)[0], support)
            if split == "validation":
                recorded = torch.tensor([sample.heading for sample in samples], dtype=features.dtype)
                fold.record_scores("recorded-yaw", fold.base_scores(recorded, config["heading_weight"])[0], support)
            folds.append((fold, scores, refs))
    verifier, training = train_verifier(args, train, frame, descriptors, train_yaw, patches)
    torch.save({"verifier": verifier.state_dict(), "source_checkpoint": str(args.checkpoint)}, args.output / "verifier.pt")
    summary, diagnostics = [], {"training": training}
    with torch.no_grad():
        for fold, scores, refs in folds:
            fold.check_relative_yaw(verifier)
            probability, delta = verifier(fold.patches[:, None] @ patches[refs].transpose(-1, -2))
            implied = yaw_add(train_yaw[refs], F.normalize(delta, dim=-1))
            fold.check_gallery_yaw(train, refs, implied)
            agreement = ((implied * fold.yaw[:, None]).sum(dim=-1).clamp(-1, 1) + 1) / 2
            for strength in (0.05, 0.10):
                match = strength * probability.sigmoid()
                fold.record_scores(f"match-only-{strength:g}", scores + match, support)
                fold.record_scores(f"relative-yaw-{strength:g}", scores + match * agreement, support)
            summary.extend(fold.summary)
            diagnostics[fold.split] = fold.diagnostics
    with (args.output / "summary.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    (args.output / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
