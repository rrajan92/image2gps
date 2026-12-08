"""Train SALAD retrieval with GPS supervision and compare heading-aware sampling."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import fmean
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from image2gps.data import ImageGPSDataset, distance_m, read_manifest, split_training
from image2gps.location_batches import InterleavedLocationBatchSampler
from image2gps.retrieval import best_view_per_anchor, weighted_position
from image2gps.train import write_predictions
from scripts.run_heading_retrieval import build_prototypes, error_summary
from scripts.run_retrieval_positions import read_predictions
from scripts.run_salad_retrieval import load_salad_features
from scripts.run_zone_query_ablation import save_csv
from submission.export_submission import import_file


class DescriptorAdapter(nn.Module):
    def __init__(self, max_residual):
        super().__init__()
        self.max_residual = max_residual
        self.layers = nn.Sequential(nn.Linear(8448, 128), nn.GELU(), nn.Linear(128, 8448))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, vectors):
        return self.adapt(vectors, self.layers[:2](vectors))

    def adapt(self, vectors, shared):
        residual = self.layers[-1](shared)
        if self.max_residual:
            scale = (residual.norm(dim=1, keepdim=True) / self.max_residual).clamp_min(1)
            residual = residual / scale
        return F.normalize(vectors + residual, dim=1)


def coordinates(samples, frame):
    return torch.tensor([frame.encode(sample.gps) for sample in samples], dtype=torch.float64)


class MatchSampler:
    """Sample GPS positives across separate captures and visually hard negatives."""

    def __init__(self, train, frame, frozen):
        self.train = train
        self.frame = frame
        local = coordinates(train, frame).float()
        self.yaw = torch.tensor([sample.heading for sample in train])
        recordings = {name: i for i, name in enumerate(dict.fromkeys(sample.recording for sample in train))}
        sessions = {name: i for i, name in enumerate(
            dict.fromkeys(sample.recording.partition("/")[0] for sample in train)
        )}
        recording_ids = torch.tensor([recordings[sample.recording] for sample in train])
        session_ids = torch.tensor([sessions[sample.recording.partition("/")[0]] for sample in train])
        self.positives, self.opposite, self.negatives = [], [], []
        for rows in torch.arange(len(train)).split(128):
            meters = torch.cdist(local[rows], local) * frame.scale_m
            other_capture = recording_ids[rows, None] != recording_ids
            other_session = session_ids[rows, None] != session_ids
            near = (meters <= 8) & other_capture
            # Prefer another session if there is one at this distance.
            near &= other_session | ~(near & other_session).any(dim=1, keepdim=True)
            distant = meters >= 20
            views = self.yaw[rows] @ self.yaw.T
            similarity = frozen[rows] @ frozen.T
            hard = similarity.masked_fill(~distant, -torch.inf).topk(32, dim=1).indices
            for eligible, yaw, negatives in zip(near, views, hard):
                self.positives.append(eligible.nonzero().flatten())
                self.opposite.append((eligible & (yaw <= -0.5)).nonzero().flatten())
                self.negatives.append(negatives)
        self.eligible = torch.tensor([bool(len(positive)) for positive in self.positives])

    def batches(self, batch_size, epoch, seed, heading, limit=None):
        rng = torch.Generator().manual_seed(seed + epoch)
        sampler = InterleavedLocationBatchSampler(self.train, self.frame, 20, batch_size, seed + epoch,
                                                  balance_exponent=0.5)
        for step, query in enumerate(sampler):
            if limit is not None and step >= limit:
                break
            query = torch.tensor(query, dtype=torch.long)
            query = query[self.eligible[query]]
            if not len(query):
                continue
            matches = []
            for i in query.tolist():
                near = self.positives[i]
                ordinary = near[torch.randint(len(near), (1,), generator=rng)]
                pool = self.opposite[i] if heading and len(self.opposite[i]) else near
                distinct = pool[pool != ordinary]
                pool = distinct if len(distinct) else pool
                second = pool[torch.randint(len(pool), (1,), generator=rng)]
                hard = self.negatives[i][torch.randperm(32, generator=rng)[:4]]
                matches.append(torch.cat((ordinary, second, hard)))
            yield query, torch.stack(matches)


def training_loss(vectors, source, matches):
    similarity = (vectors[source, None] * vectors[matches]).sum(dim=-1)
    # Treat both positives as targets. Opposite views cannot be ignored just
    # because the other positive already has high similarity.
    logits = similarity / 0.07
    pos = logits[:, :2]
    contrast = torch.cat((pos.unsqueeze(-1), logits[:, None, 2:].expand(-1, 2, -1)), dim=-1)
    return -contrast.log_softmax(dim=-1)[..., 0].mean()


@torch.no_grad()
def embed_adapter(adapter, features, device):
    return torch.cat([adapter(batch.to(device)).cpu() for batch in features.split(256)])


@torch.no_grad()
def predict(train, frame, gallery, queries):
    mapping, locations, prototypes, _ = build_prototypes(train, gallery, frame, 10, 8)
    similarity = queries @ prototypes.T
    scores = best_view_per_anchor(similarity, mapping, len(locations)).topk(5, dim=1)
    return weighted_position(scores.values, locations[scores.indices], 0.035)[0]


def scoring_groups(samples, frame, train, split):
    groups = {"all": list(range(len(samples)))}
    if split == "validation":
        sessions = defaultdict(list)
        for index, sample in enumerate(samples):
            sessions[sample.recording.partition("/")[0]].append(index)
        groups.update(sessions)
    meters = torch.cdist(coordinates(samples, frame), coordinates(train, frame)).amin(dim=1) * frame.scale_m
    groups["train-reference-within-5m"] = (meters < 5).nonzero().flatten().tolist()
    groups["train-reference-5m-or-farther"] = (meters >= 5).nonzero().flatten().tolist()
    return {group: rows for group, rows in groups.items() if rows}


def measures(args, name, vectors, samples, frame, train, *, export=True):
    gallery, validation, test = vectors
    results = []
    for split, queries in (("validation", validation), ("test", test)):
        if queries is None:
            continue
        positions = predict(train, frame, gallery, queries)
        results.extend(position_metrics(args, name, split, positions, samples[split], frame, train, export=export))
    return results


def position_metrics(args, name, split, positions, samples, frame, train, *, export=True):
    rows = []
    for sample, location in zip(samples, positions.tolist()):
        gps = frame.decode(location)
        rows.append({"image": sample.name, "predicted_latitude": gps[0], "predicted_longitude": gps[1],
                     "latitude": sample.gps[0], "longitude": sample.gps[1], "error_m": distance_m(gps, sample.gps)})
    if export:
        folder = args.output / name
        folder.mkdir(exist_ok=True)
        write_predictions(folder / f"{split}_predictions.csv", rows)
    return [{"variant": name, "split": split, "group": group,
             **error_summary([rows[index]["error_m"] for index in indices])}
            for group, indices in scoring_groups(samples, frame, train, split).items()]


def validation_score(summary):
    return next(row["mean"] for row in summary if row["split"] == "validation" and row["group"] == "all")


def fit_adapter(args, name, heading, samples, frame, train, frozen, sampler):
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    module = DescriptorAdapter(args.max_residual).to(device)
    optimizer = torch.optim.AdamW(module.parameters(), lr=args.adapter_lr, weight_decay=0.01)
    best = float("inf")
    history = []
    stage_reference = None
    best_across_sessions = None
    for epoch in range(1, args.adapter_epochs + 1):
        if args.adapter_decay_after is not None and epoch == args.adapter_decay_after + 1:
            for group in optimizer.param_groups:
                group["lr"] *= args.adapter_decay_factor
        module.train()
        losses, headings = [], []
        for query, matches in sampler.batches(96, epoch, args.seed, heading):
            indices, inverse = torch.cat((query, matches.flatten())).unique(return_inverse=True)
            vectors = module(frozen[0][indices].to(device))
            source = inverse[:len(query)].to(device)
            refs = inverse[len(query):].reshape_as(matches).to(device)
            loss = training_loss(vectors, source, refs)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(module.parameters(), 5, error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.item())
            headings.extend((sampler.yaw[query] * sampler.yaw[matches[:, 1]]).sum(dim=1).clamp(-1, 1).acos().rad2deg().tolist())
        module.eval()
        vectors = [embed_adapter(module, frozen[i], device) for i in range(2)] + [None]
        validation = measures(args, name, vectors, samples, frame, train, export=False)
        score = validation_score(validation)
        sessions = {row["group"]: {"mean": row["mean"], "p90": row["p90"]} for row in validation
                    if row["group"] != "all" and not row["group"].startswith("train-reference-")}
        history.append({"epoch": epoch, "loss": fmean(losses), "validation_mean_m": score,
                        "learning_rate": optimizer.param_groups[0]["lr"], "validation_sessions": sessions,
                        "second_positive_mean_heading_gap_deg": fmean(headings),
                        "second_positive_120deg_fraction": fmean(gap >= 120 for gap in headings)})
        if score < best:
            best = score
            best_state = {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}
            best_epoch = epoch
        if epoch == args.adapter_decay_after:
            stage_reference = sessions
        elif stage_reference and all(
            metrics[measure] <= stage_reference[session][measure]
            for session, metrics in sessions.items() for measure in ("mean", "p90")
        ) and (best_across_sessions is None or score < best_across_sessions["validation_mean_m"]):
            best_across_sessions = {
                "adapter": {key: value.detach().cpu().clone() for key, value in module.state_dict().items()},
                "epoch": epoch, "heading_balanced": heading, "max_residual": args.max_residual,
                "validation_mean_m": score,
            }
        print(f"{name}: epoch {epoch} loss {history[-1]['loss']:.3f}, validation {score:.2f} m", flush=True)
    module.load_state_dict(best_state)
    folder = args.output / name
    folder.mkdir(exist_ok=True)
    torch.save({"adapter": best_state, "epoch": best_epoch, "heading_balanced": heading,
                "max_residual": args.max_residual}, folder / "checkpoint.pt")
    if best_across_sessions is not None:
        torch.save(best_across_sessions, folder / "checkpoint-across-sessions.pt")
    (folder / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    return measures(args, name, [embed_adapter(module, x, device) for x in frozen], samples, frame, train)


def load_model(args):
    with ZipFile(args.submission / "submission.zip") as source:
        extracted = args.output / "source"
        for filename in ("model.py", "model.pt"):
            source.extract(filename, extracted)
    module = import_file(extracted / "model.py", "_salad_metric_model")
    model = module.get_model().eval()
    model.load_state_dict(torch.load(extracted / "model.pt", weights_only=True, mmap=True, map_location="cpu"))
    return model


@torch.no_grad()
def make_prefix(model, samples, args, split, device):
    folder = args.output / "prefix"
    folder.mkdir(exist_ok=True)
    path = folder / f"{split}.npy"
    stage = folder / f"{split}.tmp.npy"
    target = np.lib.format.open_memmap(stage, mode="w+", dtype=np.float16, shape=(len(samples), 257, 768))
    loader = DataLoader(ImageGPSDataset(samples, model.gps_frame), batch_size=32, num_workers=args.workers)
    offset = 0
    for batch in loader:
        x = model.backbone.embeddings(batch["image"].to(device))
        for block in model.backbone.encoder.layer[:-1]:
            x = block(x)
        count = len(x)
        target[offset:offset + count] = x.to(dtype=torch.float16, device="cpu").numpy()
        offset += count
        if offset % 512 == 0 or offset == len(samples):
            print(f"Cached SALAD blocks 1–11: {split} {offset}/{len(samples)}", flush=True)
    target.flush()
    del target
    stage.replace(path)
    return np.load(path, mmap_mode="r", allow_pickle=False)


def encode_last(model, prefix):
    tokens = model.backbone.layernorm(model.backbone.encoder.layer[-1](prefix))
    patches = tokens[:, 1:].reshape(-1, 16, 16, 768).permute(0, 3, 1, 2).contiguous()
    return model.aggregation(patches, tokens[:, 0])


@torch.no_grad()
def embed_prefix(model, bank, device):
    descriptors = []
    for start in range(0, len(bank), 64):
        x = torch.from_numpy(bank[start:start + 64].copy()).to(device, dtype=torch.float32)
        descriptors.append(encode_last(model, x).cpu())
    return torch.cat(descriptors)


def fit_last_block(args, model, samples, frame, train, sampler):
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model.requires_grad_(False)
    model.backbone.to(device)
    model.aggregation.to(device)
    block = model.backbone.encoder.layer[-1]
    block.requires_grad_(True)
    optimizer = torch.optim.AdamW(block.parameters(), lr=0.00001, weight_decay=0.01)
    banks = [make_prefix(model, rows, args, split, device) for split, rows in samples.items()]
    name = "salad-last-block"
    history, best, best_state = [], float("inf"), None
    # Zero-update control measures the effect of storing the frozen prefix in FP16.
    vectors = [embed_prefix(model, bank, device) for bank in banks]
    control = measures(args, "salad-prefix-control", vectors, samples, frame, train)
    print(f"Frozen prefix validation: {validation_score(control):.2f} m", flush=True)
    for epoch in range(1, args.block_epochs + 1):
        losses = []
        for query, matches in sampler.batches(12, epoch, args.seed, True, args.block_steps):
            indices, inverse = torch.cat((query, matches.flatten())).unique(return_inverse=True)
            x = torch.from_numpy(banks[0][indices.numpy()]).to(device, dtype=torch.float32)
            vectors = encode_last(model, x)
            loss = training_loss(vectors, inverse[:len(query)].to(device),
                                 inverse[len(query):].reshape_as(matches).to(device))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(block.parameters(), 5, error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.item())
            if len(losses) % 8 == 0:
                print(f"{name}: epoch {epoch} step {len(losses)} loss {losses[-1]:.3f}", flush=True)
        vectors = [embed_prefix(model, bank, device) for bank in banks[:2]] + [None]
        score = validation_score(measures(args, name, vectors, samples, frame, train, export=False))
        history.append({"epoch": epoch, "steps": len(losses), "loss": fmean(losses), "validation_mean_m": score})
        if score < best:
            best = score
            best_state = {key: value.detach().cpu().clone() for key, value in block.state_dict().items()}
            best_epoch = epoch
        print(f"{name}: epoch {epoch} validation {score:.2f} m", flush=True)
    block.load_state_dict(best_state)
    folder = args.output / name
    folder.mkdir(exist_ok=True)
    torch.save({"last_block": best_state, "epoch": best_epoch}, folder / "checkpoint.pt")
    (folder / "history.json").write_text(json.dumps(history, indent=2) + "\n")
    return control + measures(args, name, [embed_prefix(model, bank, device) for bank in banks], samples, frame, train)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submission", type=Path, default=Path("runs/submission-salad-global"))
    parser.add_argument("--salad-run", type=Path, default=Path("runs/image2gps-salad-frozen"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed-session-holdout"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("adapters", "last-block"), required=True)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--adapter-epochs", type=int, default=8)
    parser.add_argument("--adapter-lr", type=float, default=0.0001)
    parser.add_argument("--adapter-decay-after", type=int)
    parser.add_argument("--adapter-decay-factor", type=float, default=1 / 3)
    parser.add_argument("--adapter-variants", nargs="+", choices=("gps", "heading-balanced"),
                        default=("gps", "heading-balanced"))
    parser.add_argument("--max-residual", type=float, default=0, help="Maximum L2 size of the adapter correction")
    parser.add_argument("--block-epochs", type=int, default=3)
    parser.add_argument("--block-steps", type=int, default=40)
    parser.add_argument("--seed", type=int, default=5190)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    if min(args.adapter_epochs, args.block_epochs, args.block_steps) < 1 or args.workers < 0:
        parser.error("Training epochs and steps must be positive, and workers must be nonnegative")
    if args.max_residual < 0 or args.adapter_lr <= 0:
        parser.error("Residual bound must be nonnegative and the adapter learning rate must be positive")
    if args.adapter_decay_after is not None and (
        not 1 <= args.adapter_decay_after < args.adapter_epochs or not 0 < args.adapter_decay_factor < 1
    ):
        parser.error("Set the decay epoch before the final adapter epoch and use a factor between zero and one")
    torch.set_num_threads(4)
    args.output.mkdir(parents=True)
    model = load_model(args)
    frame = model.gps_frame
    train, val = split_training(read_manifest(args.data_dir / "train.csv", require_heading=True), 0.2, 5, args.seed)
    test = read_manifest(args.data_dir / "test.csv", require_heading=False)
    samples = {"training": train, "validation": val, "test": test}
    cache_paths = json.loads((args.salad_run / "features.json").read_text())["splits"]
    frozen = tuple(F.normalize(load_salad_features(cache_paths[split], rows)["descriptor"].float(), dim=1)
                   for split, rows in samples.items())
    sampler = MatchSampler(train, frame, frozen[0])
    print(f"{int(sampler.eligible.sum())}/{len(train)} training queries have a cross-capture positive within 8 m; "
          f"{sum(len(x)>0 for x in sampler.opposite)} have one with at least 120° yaw difference", flush=True)
    summary = measures(args, "salad-global-control", frozen, samples, frame, train)
    for split in ("validation", "test"):
        expected = read_predictions(args.submission / f"{split}_predictions.csv", samples[split])
        actual = read_predictions(args.output / "salad-global-control" / f"{split}_predictions.csv", samples[split])
        difference = fmean(distance_m(
            (float(a["predicted_latitude"]), float(a["predicted_longitude"])),
            (float(b["predicted_latitude"]), float(b["predicted_longitude"])),
        ) for a, b in zip(actual, expected))
        if difference > 0.025:
            raise ValueError(f"Frozen {split} control differs by {difference:.3f} m from the verified bundle")
    save_csv(args.output / "summary.csv", summary)
    if args.mode == "adapters":
        for variant in args.adapter_variants:
            summary.extend(fit_adapter(args, f"salad-adapter-{variant}", variant == "heading-balanced",
                                       samples, frame, train, frozen, sampler))
            save_csv(args.output / "summary.csv", summary)
    else:
        summary.extend(fit_last_block(args, model, samples, frame, train, sampler))
        save_csv(args.output / "summary.csv", summary)
    for row in summary:
        if row["group"] == "all":
            print(row["variant"], row["split"], " / ".join(f"{row[m]:.2f}" for m in ("mean", "p50", "p90")), flush=True)


if __name__ == "__main__":
    main()
