"""Learn bounded within-anchor offsets after a fixed SALAD shortlist."""

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from statistics import fmean

import torch
from torch import nn
from torch.nn import functional as F

from image2gps.data import GPSFrame, read_manifest, split_training
from image2gps.location_batches import InterleavedLocationBatchSampler
from image2gps.retrieval import best_view_per_anchor, weighted_position
from scripts.run_heading_retrieval import build_prototypes, error_summary
from scripts.run_retrieval_positions import read_predictions
from scripts.run_salad_retrieval import load_salad_features
from scripts.run_zone_query_ablation import save_csv
from scripts.train_salad_metric import DescriptorAdapter, coordinates, embed_adapter, position_metrics, validation_score


@dataclass
class Candidates:
    descriptors: torch.Tensor
    reference_indices: torch.Tensor
    anchors: torch.Tensor
    scores: torch.Tensor


@torch.no_grad()
def shortlist(queries, prototypes, mapping, locations):
    similarity = queries @ prototypes.T
    scores, anchors = best_view_per_anchor(similarity, mapping, len(locations)).topk(5, dim=1)
    matches = mapping[None, None] == anchors[:, :, None]
    references = similarity[:, None].masked_fill(~matches, -torch.inf).argmax(dim=2)
    return Candidates(queries, references, locations[anchors], scores)


@torch.no_grad()
def make_training_gallery(inputs, train, frame):
    sessions = defaultdict(list)
    for i, sample in enumerate(train):
        sessions[sample.recording.partition("/")[0]].append(i)
    if len(sessions) < 2:
        raise ValueError("Offset training needs at least two capture sessions")
    references = []
    anchors = torch.empty((len(train), 5, 2), dtype=torch.float64)
    references_by_image = torch.empty((len(train), 5), dtype=torch.long)
    scores = torch.empty((len(train), 5))
    offset = 0
    for session, queries in sessions.items():
        gallery_ids = [i for name, rows in sessions.items() if name != session for i in rows]
        gallery = [train[i] for i in gallery_ids]
        mapping, locations, prototypes, _ = build_prototypes(gallery, inputs[gallery_ids], frame, 10, 8)
        retrieved = shortlist(inputs[queries], prototypes, mapping, locations)
        anchors[queries] = retrieved.anchors
        references_by_image[queries] = retrieved.reference_indices + offset
        scores[queries] = retrieved.scores
        references.append(prototypes)
        offset += len(prototypes)
    return Candidates(inputs, references_by_image, anchors, scores), torch.cat(references)


class LocalOffsetHead(nn.Module):
    def __init__(self, max_m):
        super().__init__()
        self.max_m = max_m
        self.projection = nn.Sequential(nn.Linear(8448, 48), nn.LayerNorm(48), nn.GELU())
        self.regression = nn.Sequential(nn.Linear(4 * 48 + 4, 64), nn.LayerNorm(64), nn.GELU(), nn.Linear(64, 2))
        nn.init.zeros_(self.regression[-1].weight)
        nn.init.zeros_(self.regression[-1].bias)

    def forward(self, queries, references, positions, scores):
        query = self.projection(queries)[:, None].expand(-1, scores.shape[1], -1)
        reference = self.projection(references)
        inputs = torch.cat((query, reference, query - reference, query * reference,
                            positions.float(), scores[..., None], (scores - scores[:, :1])[..., None]), dim=-1)
        return self.max_m * self.regression(inputs).tanh()


def positions(model, candidates, references, frame, rows, *, strength=1.0):
    anchors = candidates.anchors[rows]
    scores = candidates.scores[rows]
    coarse, weights = weighted_position(scores, anchors, 0.035)
    selected = references[candidates.reference_indices[rows]]
    offsets_m = model(candidates.descriptors[rows], selected, anchors, scores)
    correction = (offsets_m * weights[..., None]).sum(dim=1) / frame.scale_m
    return coarse + strength * correction, offsets_m


@torch.no_grad()
def infer(model, candidates, references, frame, *, strength=1.0):
    return torch.cat([positions(model, candidates, references, frame, indices, strength=strength)[0]
                      for indices in torch.arange(len(candidates.scores)).split(128)])


def oracle_coverage(candidates, samples, frame, max_m):
    actual = coordinates(samples, frame)
    coarse = weighted_position(candidates.scores, candidates.anchors, 0.035)[0]
    anchor_errors = (candidates.anchors - actual[:, None]) * frame.scale_m
    coarse_error = (coarse - actual) * frame.scale_m
    one_anchor_can_reach = anchor_errors.abs().amax(dim=2).amin(dim=1) <= max_m
    remaining = (coarse_error.abs() - max_m).clamp_min(0).norm(dim=1)
    return {"single_anchor_can_reach_fraction": one_anchor_can_reach.double().mean().item(),
            "oracle_with_bounded_correction_m": error_summary(remaining.tolist())}


def fit(args, name, training, training_refs, val, refs, samples, frame):
    torch.manual_seed(args.seed)
    module = LocalOffsetHead(args.max_offset_m)
    optimizer = torch.optim.AdamW(module.parameters(), lr=0.0008, weight_decay=0.01)
    train = samples["training"]
    target = coordinates(train, frame)
    best, history = math.inf, []
    delta = (target[:, None] - training.anchors).float() * frame.scale_m
    eligible = delta.abs().amax(dim=2) <= args.max_offset_m
    coarse = weighted_position(training.scores, training.anchors, 0.035)[0]
    near_coarse = (target - coarse).norm(dim=1) * frame.scale_m <= 15
    print(f"{name}: {eligible.any(dim=1).sum().item()}/{len(train)} cross-session queries "
          f"have an anchor within offset range", flush=True)
    for epoch in range(1, args.epochs + 1):
        module.train()
        losses = []
        sampler = InterleavedLocationBatchSampler(train, frame, 20, 128, args.seed + epoch, balance_exponent=0.5)
        for rows in sampler:
            predicted, offsets = positions(module, training, training_refs, frame, rows)
            local_loss = F.smooth_l1_loss(offsets, delta[rows], reduction="none").mean(dim=2)
            local = (local_loss * eligible[rows]).sum() / eligible[rows].sum().clamp_min(1)
            final_error = (predicted - target[rows]).float() * frame.scale_m
            final_loss = F.smooth_l1_loss(final_error, torch.zeros_like(final_error), beta=3, reduction="none").mean(dim=1)
            close = near_coarse[rows]
            combined = (final_loss * close).sum() / close.sum().clamp_min(1)
            loss = local + 0.25 * combined
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(module.parameters(), 5, error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.item())
        module.eval()
        estimate = infer(module, val, refs, frame)
        score = validation_score(position_metrics(args, name, "validation", estimate, samples["validation"], frame,
                                                  train, export=False))
        history.append({"epoch": epoch, "training_loss": fmean(losses), "validation_mean_m": score})
        if score < best:
            best = score
            saved = {key: value.detach().clone() for key, value in module.state_dict().items()}
            best_epoch = epoch
        print(f"{name} epoch {epoch}: validation {score:.2f} m", flush=True)
    module.load_state_dict(saved)
    folder = args.output / name
    folder.mkdir()
    torch.save({"offset_head": saved, "epoch": best_epoch, "max_offset_m": args.max_offset_m,
                "gps_frame": asdict(frame), "descriptor_mode": args.descriptors,
                "adapter_checkpoint": str(args.adapter_checkpoint)}, folder / "checkpoint.pt")
    (folder / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed-session-holdout"))
    parser.add_argument("--salad-run", type=Path, default=Path("runs/image2gps-salad-frozen"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--descriptors", choices=("frozen", "gps-aux"), required=True)
    parser.add_argument("--adapter-checkpoint", type=Path, default=Path("runs/image2gps-salad-multitask/gps-aux/checkpoint.pt"))
    parser.add_argument("--reference", type=Path, required=True, help="directory with matched coarse predictions")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--max-offset-m", type=float, default=5)
    parser.add_argument("--seed", type=int, default=5190)
    args = parser.parse_args()
    if args.output.exists() or args.epochs < 1 or not math.isfinite(args.max_offset_m) or args.max_offset_m <= 0:
        parser.error("Use a new output folder, positive epochs, and a positive finite offset bound.")
    torch.set_num_threads(4)
    train, validation = split_training(read_manifest(args.data_dir / "train.csv", require_heading=True), 0.2, 5, args.seed)
    test = read_manifest(args.data_dir / "test.csv", require_heading=False)
    samples = {"training": train, "validation": validation, "test": test}
    frame = GPSFrame.fit(train)
    paths = json.loads((args.salad_run / "features.json").read_text())["splits"]
    features = {split: F.normalize(load_salad_features(paths[split], rows)["descriptor"].float(), dim=1)
                for split, rows in samples.items()}
    if args.descriptors == "gps-aux":
        state = torch.load(args.adapter_checkpoint, weights_only=True)
        if Path(state["salad_run"]).resolve() != args.salad_run.resolve() or GPSFrame(**state["gps_frame"]) != frame:
            raise ValueError("The adapter was trained on a different SALAD feature set or GPS frame")
        module = DescriptorAdapter(state["max_residual"]).eval()
        module.load_state_dict({k.removeprefix("adapter."): value for k, value in state["model"].items()
                                if k.startswith("adapter.")})
        features = {split: embed_adapter(module, rows, torch.device("cpu")) for split, rows in features.items()}
    args.output.mkdir(parents=True)
    (args.output / "config.json").write_text(json.dumps(vars(args), indent=2, default=str) + "\n")
    references = build_prototypes(train, features["training"], frame, 10, 8)
    mapping, anchors, prototypes, _ = references
    candidates = {split: shortlist(features[split], prototypes, mapping, anchors) for split in ("validation", "test")}
    summary = []
    diagnostics = {}
    for split, retrieved in candidates.items():
        baseline = weighted_position(retrieved.scores, retrieved.anchors, 0.035)[0]
        summary.extend(position_metrics(args, "coarse-anchor-vote", split, baseline, samples[split], frame, train))
        prior = read_predictions(args.reference / f"{split}_predictions.csv", samples[split])
        current = read_predictions(args.output / "coarse-anchor-vote" / f"{split}_predictions.csv", samples[split])
        differences = [max(abs(float(a[field]) - float(b[field])) for field in ("predicted_latitude", "predicted_longitude"))
                       for a, b in zip(prior, current)]
        if fmean(differences) > 3e-7:
            raise ValueError(f"The coarse {split} output did not reproduce the comparison run")
        diagnostics[split] = oracle_coverage(retrieved, samples[split], frame, args.max_offset_m)
    training, training_refs = make_training_gallery(features["training"], train, frame)
    model = fit(args, "learned-anchor-offset", training, training_refs, candidates["validation"], prototypes,
                samples, frame)
    for split, retrieved in candidates.items():
        for name, strength in (("learned-anchor-offset", 1.0), ("half-learned-anchor-offset", 0.5)):
            estimate = infer(model, retrieved, prototypes, frame, strength=strength)
            summary.extend(position_metrics(args, name, split, estimate, samples[split], frame, train))
    save_csv(args.output / "summary.csv", summary)
    (args.output / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n")
    for row in summary:
        if row["group"] == "all" or row["group"].startswith("2026"):
            print(row["variant"], row["split"], row["group"],
                  " / ".join(f"{row[k]:.2f}" for k in ("mean", "p50", "p90")), flush=True)


if __name__ == "__main__":
    main()
