"""Compare frozen SALAD anchor evidence and train campus heads if it adds coverage."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from image2gps.data import GPSFrame, read_manifest, split_training
from image2gps.location_batches import InterleavedLocationBatchSampler
from image2gps.model import projection
from image2gps.retrieval import best_view_per_anchor, descriptor, heading_scores, patch_reference_ids, patch_similarity, weighted_position
from image2gps.train import write_predictions
from image2gps.zones import zone_loss, zone_targets
from scripts.run_dinov2_partial_finetune import encode_predictions, heading_errors_deg
from scripts.run_heading_retrieval import build_prototypes, cell, error_summary, image_anchor_ids, summarize
from scripts.run_retrieval_positions import read_predictions
from scripts.run_zone_query_ablation import save_csv
from submission.verify_submission import reference_model


def load_salad_features(path, samples):
    features = torch.load(path, map_location="cpu", weights_only=True)
    if features["images"] != [sample.name for sample in samples]:
        raise ValueError(f"SALAD feature order differs from the manifest in {path}")
    return features


def reciprocal_fusion(first, second, count):
    ranks = torch.arange(1, first.shape[1] + 1, dtype=first.dtype).expand_as(first)
    def reciprocal(values):
        order = values.argsort(dim=1, descending=True)
        return torch.empty_like(values).scatter_(1, order, (5 + ranks).reciprocal())
    return (reciprocal(first) + reciprocal(second)).topk(count, dim=1).indices


class AnchorBank:
    def __init__(self, samples, frame, vectors, patches, headings):
        self.vectors = vectors
        self.patches = F.normalize(patches.float().reshape(len(samples), 16, -1), dim=-1)
        self.headings = headings
        self.bank = build_prototypes(samples, vectors, frame, 10, 8)
        self.image_ids = image_anchor_ids(samples, frame, 10, 8)

    def similarities(self, query):
        prototypes = query @ self.bank[2].T
        return prototypes, best_view_per_anchor(prototypes, self.bank[0], len(self.bank[1]))

    def rerank(self, query, patches, orientation, similarities, ids, config):
        weight = config["heading_weight"]
        orientation = F.normalize(orientation, dim=-1)
        ref = patch_reference_ids(query, orientation, ids, self.image_ids, self.vectors, self.headings, weight)
        patches = F.normalize(patches.float().reshape(len(query), 16, -1), dim=-1)
        matches = torch.cat([patch_similarity(p, self.patches[r]) for p, r in zip(patches.split(32), ref.split(32))])
        return heading_scores(similarities, orientation, self.bank, ids, weight) + config["patch_weight"] * matches


class SaladHeads(nn.Module):
    def __init__(self, zones, width):
        super().__init__()
        self.register_buffer("zone_cells", zones)
        self.zone_width, self.zone_mode = width, "soft"
        self.shared = projection(768, 256)
        self.location = nn.Linear(256, 2)
        self.gem = nn.Linear(768, 2, bias=False)
        self.strips = projection(4 * 768, 128)
        self.heading = nn.Linear(384, 2)
        self.zones = nn.Linear(1024, len(zones))
        self.offset = nn.Sequential(nn.Linear(1024 + len(zones), 128), nn.LayerNorm(128), nn.GELU(), nn.Linear(128, 2))
        nn.init.zeros_(self.offset[-1].weight)
        nn.init.zeros_(self.offset[-1].bias)

    def forward(self, features):
        cls, strips, gem = features.float().split((768, 4 * 768, 768), dim=-1)
        shared = self.shared(cls)
        context = torch.cat((shared, gem), dim=-1)
        zones = self.zones(context)
        position = self.location(shared) + self.gem(gem) + self.offset(torch.cat((context, zones.softmax(dim=-1)), dim=-1))
        heading = self.heading(torch.cat((shared, self.strips(strips)), dim=-1))
        return {"position": position, "heading": heading, "zone_logits": zones}


def train_heads(args, model, frame, train, val, train_features, val_features, headings):
    torch.manual_seed(args.seed)
    head = SaladHeads(model.zone_cells, model.zone_width)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.001)
    sampler = InterleavedLocationBatchSampler(train, frame, 20, 64, args.seed, balance_exponent=0.5)
    train_positions = torch.tensor([frame.encode(sample.gps) for sample in train])
    val_positions = torch.tensor([frame.encode(sample.gps) for sample in val])
    zone_ids, covered = zone_targets(train_positions, head.zone_cells, head.zone_width)
    best, history = float("inf"), []
    for epoch in range(1, args.epochs + 1):
        head.train()
        for indices in sampler:
            prediction = head(train_features[indices])
            loss = zone_loss(head, prediction, train_positions[indices], zone_ids[indices], covered[indices], 0.25, training=True)
            loss = loss + 0.05 * F.mse_loss(prediction["heading"], headings[indices])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 5, error_if_nonfinite=True)
            optimizer.step()
        head.eval()
        with torch.no_grad():
            validation = head(val_features)
            score = (validation["position"] - val_positions).norm(dim=-1).mean().item() * frame.scale_m
            mae = heading_errors_deg(validation["heading"], torch.tensor([s.heading for s in val])).mean().item()
        history.append({"epoch": epoch, "validation_gps_mean_m": score, "heading_mae_deg": mae})
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f"SALAD heads epoch {epoch}: {score:.2f} m GPS, {mae:.2f}° heading MAE", flush=True)
        if score < best:
            best = score
            best_state = {key: value.detach().clone() for key, value in head.state_dict().items()}
            best_epoch = epoch
    head.load_state_dict(best_state)
    torch.save({"head": best_state, "epoch": best_epoch, "pooling": "cls-gem-strips", "feature_source": str(args.salad_run)},
               args.output / "salad-gps-heads.pt")
    (args.output / "training.json").write_text(json.dumps({"best_epoch": best_epoch, "history": history}, indent=2) + "\n")
    return head


def groups_for(samples, old, split):
    groups = {"all": list(range(len(samples)))}
    if split == "validation":
        sessions = defaultdict(list)
        for i, sample in enumerate(samples):
            sessions[sample.recording.partition("/")[0]].append(i)
        groups.update(sessions)
        groups["incumbent-worst-60"] = sorted(groups["all"], key=lambda i: float(old[i]["error_m"]))[-60:]
    return groups


def coverage_report(split, groups, distance, candidates):
    nearest = {name: distance.gather(1, ids).amin(dim=1) for name, ids in candidates.items()}
    closest = []
    complement = {}
    original, salad = (nearest[name] <= 20 for name in ("incumbent-five", "salad-five"))
    for group, rows in groups.items():
        for name, errors in nearest.items():
            selected = errors[rows]
            closest.append({"split": split, "group": group, "shortlist": name, **error_summary(selected.tolist()),
                            "within_20m": (selected <= 20).float().mean().item()})
        left, right = original[rows], salad[rows]
        complement[group] = {"both": int((left & right).sum()), "incumbent_only": int((left & ~right).sum()),
                             "salad_only": int((~left & right).sum()), "neither": int((~left & ~right).sum())}
    return closest, complement


def score_positions(args, split, name, samples, positions, frame, support, groups, heading=None):
    rows, _ = summarize(name, split, samples, positions, frame, support, [])
    result = [{"variant": name, "split": split, "metric": "gps_error_m", "group": group,
               **error_summary([rows[i]["error_m"] for i in indices])} for group, indices in groups.items()]
    if split == "validation" and heading is not None:
        angular = heading_errors_deg(heading, torch.tensor([sample.heading for sample in samples])).tolist()
        result.extend({"variant": name, "split": split, "metric": "heading_error_deg", "group": group,
                       **error_summary([angular[i] for i in indices])} for group, indices in groups.items())
    write_predictions(args.output / f"{split}_{name}.csv", rows)
    print(split, name, " / ".join(f"{result[0][key]:.2f}" for key in ("mean", "p50", "p90")), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--deployment-run", type=Path, required=True)
    parser.add_argument("--incumbent-feature-dir", type=Path, required=True)
    parser.add_argument("--salad-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reuse-head", type=Path, help="reuse a GPS/heading head trained on these SALAD features")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed-session-holdout"))
    parser.add_argument("--seed", type=int, default=5190)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    if args.epochs < 1 or args.output.exists():
        parser.error("Use positive epochs and a new output path")
    torch.set_num_threads(4)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    frame = GPSFrame(**checkpoint["gps_frame"])
    model = reference_model(checkpoint)
    config = json.loads((args.deployment_run / "metrics.json").read_text())["deployment_gate"]
    train, val = split_training(read_manifest(args.data_dir / "train.csv", require_heading=True), 0.2, 5, args.seed)
    if [sample.name for sample in val] != checkpoint["validation_images"]:
        raise ValueError("Validation split differs from the incumbent checkpoint")
    test = read_manifest(args.data_dir / "test.csv", require_heading=False)
    feature_paths = json.loads((args.salad_run / "features.json").read_text())["splits"]
    salad_train = load_salad_features(feature_paths["training"], train)
    dino_train = torch.load(args.incumbent_feature_dir / "training.pt", map_location="cpu", weights_only=True)
    labels = torch.tensor([sample.heading for sample in train])
    dino_bank = AnchorBank(train, frame, descriptor(dino_train, model.hidden_size), dino_train[:, 6 * model.hidden_size:], labels)
    salad_bank = AnchorBank(train, frame, F.normalize(salad_train["descriptor"].float(), dim=1), salad_train["patches"], labels)
    if not torch.equal(dino_bank.bank[1], salad_bank.bank[1]):
        raise ValueError("The two encoders do not vote over identical geographic anchors")
    locations = dino_bank.bank[1]
    support = Counter(cell(frame.encode(sample.gps), 20 / frame.scale_m) for sample in train)
    args.output.mkdir(parents=True)
    coverage, diagnostics, folds = [], {}, {}
    with torch.no_grad():
        for split, samples in (("validation", val), ("test", test)):
            dino = torch.load(args.incumbent_feature_dir / f"{split}.pt", map_location="cpu", weights_only=True)
            salad = load_salad_features(feature_paths[split], samples)
            dino_query = descriptor(dino, model.hidden_size)
            salad_query = F.normalize(salad["descriptor"].float(), dim=1)
            dino_prototypes, dino_scores = dino_bank.similarities(dino_query)
            salad_prototypes, salad_scores = salad_bank.similarities(salad_query)
            k = config["candidates"]
            left, right = dino_scores.topk(k, dim=1).indices, salad_scores.topk(k, dim=1).indices
            fused = reciprocal_fusion(dino_scores, salad_scores, k)
            candidates = {"incumbent-five": left, "salad-five": right, "fused-five": fused, "union-up-to-ten": torch.cat((left, right), dim=1)}
            old = read_predictions(args.deployment_run / f"{split}_predictions.csv", samples)
            groups = groups_for(samples, old, split)
            truth = torch.tensor([frame.encode(sample.gps) for sample in samples], dtype=torch.float64)
            nearest, joined = coverage_report(split, groups, torch.cdist(truth, locations) * frame.scale_m, candidates)
            coverage.extend(nearest)
            diagnostics[split] = joined
            print(split, "coverage at 20 m", {group: counts for group, counts in joined.items()}, flush=True)
            folds[split] = (samples, dino, salad, dino_query, salad_query, dino_prototypes, salad_prototypes,
                            candidates, groups, old)
    save_csv(args.output / "coverage.csv", coverage)
    (args.output / "coverage.json").write_text(json.dumps(diagnostics, indent=2) + "\n")
    has_complement = diagnostics["validation"]["all"]["salad_only"] > 0
    head = None
    if args.reuse_head is not None:
        saved = torch.load(args.reuse_head, map_location="cpu", weights_only=True)
        if Path(saved["feature_source"]).resolve() != args.salad_run.resolve():
            raise ValueError("The cached heads were trained on a different SALAD run")
        head = SaladHeads(model.zone_cells, model.zone_width).eval()
        head.load_state_dict(saved["head"])
    elif has_complement:
        head = train_heads(args, model, frame, train, val, salad_train["pooled"], folds["validation"][2]["pooled"], labels)
    summary = []
    with torch.no_grad():
        for split, fold in folds.items():
            samples, dino, salad, query, salad_query, proto, salad_proto, candidates, groups, saved = fold
            outputs = model.predict_embeddings(dino[:, :6 * model.hidden_size])
            old = encode_predictions(saved, frame)
            blend = torch.tensor([float(row["retrieval_weight"]) for row in saved], dtype=torch.float64)
            baseline = outputs["position"].double()
            patch = dino[:, 6 * model.hidden_size:]
            ids = candidates["fused-five"]
            dino_scores = dino_bank.rerank(query, patch, outputs["heading"], proto, ids, config)
            fused_position = weighted_position(dino_scores, locations[ids], config["temperature"])[0]
            variants = {"incumbent-26.6": (old, outputs["heading"]),
                        "fused-shortlist-dino-rerank": (baseline.lerp(fused_position, blend[:, None]), outputs["heading"])}
            if head is not None:
                learned = head(salad["pooled"])
                salad_ids = candidates["salad-five"]
                scores = salad_bank.rerank(salad_query, salad["patches"], learned["heading"], salad_proto, salad_ids, config)
                retrieved = weighted_position(scores, locations[salad_ids], config["temperature"])[0]
                gps = learned["position"].double()
                variants["salad-neural"] = gps, learned["heading"]
                variants["salad-only"] = gps.lerp(retrieved, blend[:, None]), learned["heading"]
                matched_salad = salad_bank.rerank(salad_query, salad["patches"], learned["heading"], salad_proto, ids, config)
                paired = weighted_position((dino_scores + matched_salad) / 2, locations[ids], config["temperature"])[0]
                variants["combined-rerank"] = baseline.lerp(paired, blend[:, None]), outputs["heading"]
                salad_first_dino = dino_bank.rerank(query, patch, outputs["heading"], proto, salad_ids, config)
                salad_first = weighted_position((salad_first_dino + scores) / 2, locations[salad_ids], config["temperature"])[0]
                variants["salad-shortlist-combined-rerank"] = baseline.lerp(salad_first, blend[:, None]), outputs["heading"]
                shared_yaw_dino = dino_bank.rerank(query, patch, learned["heading"], proto, ids, config)
                shared_yaw = weighted_position((shared_yaw_dino + matched_salad) / 2, locations[ids], config["temperature"])[0]
                variants["combined-rerank-salad-heading"] = baseline.lerp(shared_yaw, blend[:, None]), learned["heading"]
            for name, (position, heading) in variants.items():
                summary.extend(score_positions(args, split, name, samples, position, frame, support, groups, heading))
    save_csv(args.output / "summary.csv", summary)


if __name__ == "__main__":
    main()
