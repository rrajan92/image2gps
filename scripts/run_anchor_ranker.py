"""Measure shortlist headroom and fit an anchor ranker on cross-session matches."""

import argparse
from collections import Counter, defaultdict
from copy import copy
import csv
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from image2gps.data import GPSFrame, read_manifest, split_training
from image2gps.location_batches import InterleavedLocationBatchSampler
from image2gps.retrieval import best_view_per_anchor, descriptor, heading_scores, patch_reference_ids, patch_similarity, visual_candidates
from scripts.run_bearing_gps_ablation import prepare
from scripts.run_heading_retrieval import add_retrieval_arguments, build_prototypes, cached_clean_views, cell, error_summary, image_anchor_ids
from scripts.run_patch_reranking import patch_feature_model
from scripts.run_relative_yaw_verification import RetrievalFold
from submission.verify_submission import reference_model


def make_gallery(samples, frame, args, descriptors, headings, patches):
    bank = build_prototypes(samples, descriptors, frame, args.anchor_width_m, args.heading_bins)
    gallery = image_anchor_ids(samples, frame, args.anchor_width_m, args.heading_bins), descriptors, headings, patches
    return bank, gallery


def rank_inputs(query, query_yaw, query_patches, similarity, ids, bank, gallery, config):
    image_ids, descriptors, headings, patches = gallery
    prototype = best_view_per_anchor(similarity, bank[0], len(bank[1])).gather(1, ids)
    refs = patch_reference_ids(query, query_yaw, ids, image_ids, descriptors, headings, 0)
    reference_visual = (query[:, None] * descriptors[refs]).sum(dim=-1)
    reference_yaw = (query_yaw[:, None] * headings[refs]).sum(dim=-1)
    local = torch.cat([patch_similarity(q, patches[r]) for q, r in zip(query_patches.split(32), refs.split(32))])
    yaw_bonus = (heading_scores(similarity, query_yaw, bank, ids, config["heading_weight"]) - prototype)
    # The candidate set and patch reference are identical for the two learned rankers.
    visual = torch.stack((prototype, reference_visual, local), dim=-1)
    yaw = torch.stack((reference_yaw, yaw_bonus / config["heading_weight"]), dim=-1)
    return torch.cat((visual, yaw), dim=-1), prototype + config["patch_weight"] * local


def make_training_lists(args, config, model, frame, samples, spatial, descriptors, headings, patches, predicted_yaw):
    sessions = defaultdict(list)
    for i, sample in enumerate(samples):
        sessions[sample.recording.partition("/")[0]].append(i)
    if len(sessions) < 2:
        raise ValueError("Cross-session retrieval requires at least two capture sessions")
    targets = torch.tensor([frame.encode(sample.gps) for sample in samples], dtype=torch.float64)
    inputs = torch.empty(len(samples), args.candidates, 5)
    scores = torch.empty(len(samples), args.candidates)
    distances = torch.empty_like(scores)
    for name, rows in sessions.items():
        include = torch.ones(len(samples), dtype=torch.bool)
        include[rows] = False
        gallery_rows = include.nonzero().flatten()
        bank, gallery = make_gallery([samples[i] for i in gallery_rows.tolist()], frame, args,
                                     descriptors[gallery_rows], headings[gallery_rows], patches[gallery_rows])
        if len(bank[1]) < args.candidates:
            raise ValueError(f"Too few gallery anchors after excluding {name}")
        for query_rows in torch.tensor(rows).split(96):
            similarity, _, ids, points = visual_candidates(spatial[query_rows, :model.spatial_base_width],
                                                            model.hidden_size, bank, args.candidates)
            inputs[query_rows], scores[query_rows] = rank_inputs(
                descriptors[query_rows], predicted_yaw[query_rows], patches[query_rows], similarity, ids, bank, gallery, config,
            )
            distances[query_rows] = ((points - targets[query_rows, None]).norm(dim=-1) * frame.scale_m).float()
        print(f"Held out {name}: {len(rows)} queries, {len(gallery_rows)} eligible reference images", flush=True)
    return inputs, scores, distances


class AnchorRanker(nn.Module):
    def __init__(self, values):
        super().__init__()
        flat = values.flatten(0, 1)
        self.register_buffer("mean", flat.mean(dim=0))
        self.register_buffer("scale", flat.std(dim=0).clamp_min(0.001))
        self.layers = nn.Sequential(nn.Linear(values.shape[-1], 32), nn.GELU(), nn.Linear(32, 1))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, x):
        return self.layers(((x - self.mean) / self.scale).clamp(-6, 6)).squeeze(-1)


def fit_ranker(args, frame, training, features, baseline_scores, distances, use_yaw, seed):
    torch.manual_seed(seed)
    ranker = AnchorRanker(features)
    optimizer = torch.optim.AdamW(ranker.parameters(), lr=0.003, weight_decay=0.001)
    sampler = InterleavedLocationBatchSampler(training, frame, 20, 128, seed, balance_exponent=0.5)
    target = (-distances / 12).softmax(dim=1)
    relevance = (-distances.amin(dim=1) / 60).exp()
    history = []
    for _ in range(args.epochs):
        total = 0.0
        for indices in sampler:
            logits = baseline_scores[indices] / args.temperature + ranker(features[indices])
            losses = -(target[indices] * logits.log_softmax(dim=1)).sum(dim=1)
            loss = (relevance[indices] * losses).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(indices)
        history.append(total / sampler.size)
    print(f"Ranker seed {seed}, yaw={use_yaw}: training loss {history[0]:.3f} → {history[-1]:.3f}", flush=True)
    return ranker.eval(), history


def record_sessions(fold):
    sessions = defaultdict(list)
    for i, sample in enumerate(fold.samples):
        sessions[sample.recording.partition("/")[0] or fold.split].append(i)
    for variant, diagnostics in fold.diagnostics.items():
        with (fold.args.output / f"{fold.split}_{variant}.csv").open(encoding="utf-8", newline="") as file:
            rows = list(csv.DictReader(file))
        diagnostics["sessions"] = {name: error_summary([float(rows[i]["error_m"]) for i in indices])
                                   for name, indices in sessions.items()}


def measure_oracle(fold, support, name="nearest-anchor-oracle"):
    distances = torch.tensor(fold.candidate_errors, dtype=fold.neural.dtype)
    chosen = distances.argmin(dim=1, keepdim=True)
    oracle = torch.full_like(distances, -torch.inf).scatter_(1, chosen, 0)
    fold.record_scores(name, oracle, support)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_retrieval_arguments(parser)
    parser.add_argument("--deployment-run", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--fit-seeds", nargs="+", type=int, default=(5190, 5191))
    parser.add_argument("--wider-shortlists", nargs="*", type=int, default=(10, 20))
    parser.add_argument("--training-queries", choices=("all", "covered-stills"), default="all")
    args = parser.parse_args()
    if args.epochs < 1 or len(set(args.fit_seeds)) != len(args.fit_seeds) or args.output.exists():
        parser.error("Use positive epochs, distinct fit seeds, and a new output directory")
    torch.set_num_threads(4)
    config = json.loads((args.deployment_run / "metrics.json").read_text(encoding="utf-8"))["deployment_gate"]
    args.candidates, args.temperature = config["candidates"], config["temperature"]
    if any(width <= args.candidates or width > config["anchors"] for width in args.wider_shortlists) or (
        len(set(args.wider_shortlists)) != len(args.wider_shortlists)
    ):
        parser.error("Wider shortlist sizes must be distinct and between the deployed size and the number of anchors")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    frame = GPSFrame(**checkpoint["gps_frame"])
    model = patch_feature_model(reference_model(checkpoint))
    train, val = split_training(read_manifest(args.data_dir / "train.csv", require_heading=True), 0.2, 5, args.seed)
    if [sample.name for sample in val] != checkpoint["validation_images"]:
        raise ValueError("Validation split does not match the original checkpoint")
    test = read_manifest(args.data_dir / "test.csv", require_heading=False)
    args.output.mkdir(parents=True, exist_ok=False)
    support = Counter(cell(frame.encode(sample.gps), 20 / frame.scale_m) for sample in train)
    with torch.no_grad():
        spatial = cached_clean_views(model, train, frame, args, "training")
        descriptors = descriptor(spatial, model.hidden_size)
        patch_grid, _, train_predicted, _ = prepare(model, spatial)
        train_predicted = F.normalize(train_predicted, dim=-1)
        patches = F.normalize(patch_grid, dim=-1)
        headings = torch.tensor([sample.heading for sample in train], dtype=descriptors.dtype)
        bank, gallery = make_gallery(train, frame, args, descriptors, headings, patches)
        folds = []
        for split, samples in (("validation", val), ("test", test)):
            fold = RetrievalFold(args, config, model, bank, frame, gallery, samples, split)
            original, _ = fold.base_scores(fold.yaw, config["heading_weight"])
            fold.record_scores("incumbent", original, support)
            measure_oracle(fold, support)
            rank_features, visual = rank_inputs(fold.query, fold.yaw, fold.patches, fold.similarity,
                                                fold.ids, bank, gallery, config)
            fold.record_scores("visual-only", visual, support)
            for width in args.wider_shortlists:
                wider_args = copy(args)
                wider_args.candidates = width
                wider = RetrievalFold(wider_args, config, model, bank, frame, gallery, samples, split)
                wide_scores, _ = wider.base_scores(wider.yaw, config["heading_weight"])
                wider.record_scores(f"patch-rerank-{width}", wide_scores, support)
                measure_oracle(wider, support, f"nearest-anchor-oracle-{width}")
                fold.summary.extend(wider.summary)
                fold.diagnostics.update(wider.diagnostics)
            folds.append((fold, original, rank_features, visual))
        train_features, train_visual, distances = make_training_lists(
            args, config, model, frame, train, spatial, descriptors, headings, patches, train_predicted,
        )
    covered = distances.amin(dim=1) <= 20
    still = torch.tensor([not sample.is_video_frame for sample in train])
    coverage = {"all": covered.float().mean().item()}
    for mode, eligible in (("still", still), ("video", ~still)):
        if eligible.any():
            coverage[mode] = covered[eligible].float().mean().item()
    if args.training_queries == "covered-stills":
        indices = (covered & still).nonzero().flatten()
        if not len(indices):
            raise ValueError("No still training queries have a candidate within 20 m")
        train = [train[i] for i in indices.tolist()]
        train_features, train_visual, distances = train_features[indices], train_visual[indices], distances[indices]
        print(f"Training only on {len(train)} still queries with a candidate within 20 m", flush=True)
    history = {}
    heads = defaultdict(list)
    for use_yaw, mode in ((False, "visual"), (True, "yaw")):
        for seed in args.fit_seeds:
            model_inputs = train_features if use_yaw else train_features[..., :3]
            ranker, losses = fit_ranker(args, frame, train, model_inputs, train_visual, distances, use_yaw, seed)
            heads[mode].append(ranker)
            history[f"{mode}-{seed}"] = losses
            torch.save(ranker.state_dict(), args.output / f"ranker-{mode}-{seed}.pt")
    diagnostics = {"training": {"queries": len(train), "query_mode": args.training_queries,
                                "coverage_before_query_filtering": coverage, "loss": history}}
    summary = []
    with torch.no_grad():
        for fold, original, rank_features, visual in folds:
            for mode, rankers in heads.items():
                features = rank_features if mode == "yaw" else rank_features[..., :3]
                residual = torch.stack([ranker(features) for ranker in rankers]).mean(dim=0)
                learned = visual + args.temperature * residual
                fold.record_scores(f"ranker-{mode}", learned, support)
                fold.record_scores(f"ranker-{mode}-half", original.lerp(learned, 0.5), support)
            record_sessions(fold)
            summary.extend(fold.summary)
            diagnostics[fold.split] = fold.diagnostics
    with (args.output / "summary.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    (args.output / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
