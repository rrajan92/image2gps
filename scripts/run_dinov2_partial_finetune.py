"""Continue the deployed GPS heads with a frozen or partially unfrozen DINOv2 backbone."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from image2gps.data import GPSFrame, distance_m, read_manifest, split_training
from image2gps.features import cache_path
from image2gps.location_batches import InterleavedLocationBatchSampler
from image2gps.train import make_loader, write_predictions
from image2gps.zones import zone_loss, zone_targets
from scripts.run_heading_retrieval import add_retrieval_arguments, cell, error_summary
from scripts.run_retrieval_positions import read_predictions
from scripts.run_zone_query_ablation import output_rows, save_csv
from submission.verify_submission import reference_model


def cache_hashes(folder):
    result = {}
    for path in sorted(folder.glob("*.pt")):
        with path.open("rb") as file:
            result[path.name] = file_digest(file, "sha256").hexdigest()
    return result


@torch.no_grad()
def encode_prefix(backbone, images, split_at):
    tokens = backbone.embeddings(images)
    for layer in backbone.encoder.layer[:split_at]:
        tokens = layer(tokens)
    return tokens


def encode_suffix(model, tokens, split_at, *, include_patches=False):
    backbone = model.backbone
    for layer in backbone.encoder.layer[split_at:]:
        tokens = layer(tokens)
    tokens = backbone.layernorm(tokens)
    side = math.isqrt(tokens.shape[1] - 1)
    patches = tokens[:, 1:].reshape(len(tokens), side, side, model.hidden_size).permute(0, 3, 1, 2).contiguous()
    strips = F.adaptive_avg_pool2d(patches, (1, 4)).flatten(1)
    gem = F.softplus(patches).pow(3).mean(dim=(2, 3)).pow(1 / 3)
    features = [tokens[:, 0], strips, F.layer_norm(gem, (model.hidden_size,))]
    if include_patches:
        features.append(F.adaptive_avg_pool2d(patches, (4, 4)).flatten(2).transpose(1, 2).flatten(1))
    return torch.cat(features, dim=1)


def prefix_features(args, model, samples, frame, device, split, split_at):
    return prefix_feature_banks(args, model, samples, frame, device, split, (split_at,))[split_at]


def prefix_feature_banks(args, model, samples, frame, device, split, depths):
    loader_args = SimpleNamespace(**vars(args))
    loader_args.batch_size = args.prefix_batch_size
    clean = make_loader(samples, frame, loader_args, device)
    loaders = (clean,)
    if split == "training":
        loaders += (make_loader(samples, frame, loader_args, device, training=True),)
    old_key = cache_path(model, loaders, loader_args, device, split).stem
    token_count = 1 + (clean.dataset.transform.size[0] // model.backbone.config.patch_size) ** 2
    shape = len(loaders), len(samples), token_count, model.hidden_size
    paths = {depth: args.prefix_cache_dir / f"{old_key}-prefix-{depth}-fp16-v1.npy" for depth in sorted(set(depths))}
    banks = {}
    for depth, path in paths.items():
        if not path.exists():
            continue
        features = np.load(path, mmap_mode="r", allow_pickle=False)
        if features.shape != shape or features.dtype != np.float16:
            raise ValueError(f"Incompatible prefix cache at {path}")
        print(f"Reused {split} prefix cache at {path}", flush=True)
        banks[depth] = features
    missing = {depth: path for depth, path in paths.items() if depth not in banks}
    if not missing:
        return banks
    args.prefix_cache_dir.mkdir(parents=True, exist_ok=True)
    temporary = {}
    try:
        for depth in missing:
            with NamedTemporaryFile(dir=args.prefix_cache_dir, suffix=".npy", delete=False) as staged:
                temporary[depth] = Path(staged.name)
        staged_banks = {depth: np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=shape)
                        for depth, path in temporary.items()}
        sample_indices = {sample.name: index for index, sample in enumerate(samples)}
        deepest = max(missing)
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(args.seed)
            for view, loader in enumerate(loaders):
                encoded = 0
                for batch in loader:
                    indices = [sample_indices[name] for name in batch["name"]]
                    tokens = model.backbone.embeddings(batch["image"].to(device))
                    for depth, layer in enumerate(model.backbone.encoder.layer[:deepest], start=1):
                        tokens = layer(tokens)
                        if depth in staged_banks:
                            staged_banks[depth][view, indices] = tokens.to(device="cpu", dtype=torch.float16).numpy()
                    encoded += len(indices)
                    if encoded == len(samples) or encoded // 1024 != (encoded - len(indices)) // 1024:
                        print(f"Cached {split} view {view + 1}/{len(loaders)} at blocks {','.join(map(str, missing))}: "
                              f"{encoded}/{len(samples)} images", flush=True)
        for depth, path in missing.items():
            memmap = staged_banks.pop(depth)
            memmap.flush()
            del memmap
            temporary[depth].replace(path)
            banks[depth] = np.load(path, mmap_mode="r", allow_pickle=False)
    finally:
        for path in temporary.values():
            path.unlink(missing_ok=True)
    return banks


def token_batch(bank, views, indices, device):
    return torch.from_numpy(bank[views, indices]).to(device=device, dtype=torch.float32)


def encode_predictions(rows, frame):
    points = [frame.encode((float(row["predicted_latitude"]), float(row["predicted_longitude"]))) for row in rows]
    return torch.tensor(points, dtype=torch.float64)


def heading_errors_deg(prediction, labels):
    observed = torch.atan2(labels[:, 0], labels[:, 1])
    angles = torch.atan2(prediction[:, 0], prediction[:, 1])
    delta = angles - observed
    return torch.atan2(delta.sin(), delta.cos()).abs().rad2deg()


@torch.no_grad()
def make_frozen_features(args, model, prefixes, split_at, device):
    out = []
    for view in range(len(prefixes)):
        batches = []
        for indices in torch.arange(prefixes.shape[1]).split(args.fit_batch_size):
            tokens = token_batch(prefixes, view, indices.numpy(), device)
            batches.append(encode_suffix(model, tokens, split_at).cpu())
        out.append(torch.cat(batches))
    return torch.stack(out)


@torch.no_grad()
def inference(args, model, features, split_at, device, use_prefix):
    model.eval()
    size = features.shape[1]
    positions, headings = [], []
    for indices in torch.arange(size).split(args.fit_batch_size):
        encoded = (encode_suffix(model, token_batch(features, 0, indices.numpy(), device), split_at)
                   if use_prefix else features[0, indices].to(device))
        heads = model.predict_embeddings(encoded)
        positions.append(heads["position"].cpu().double())
        headings.append(heads["heading"].cpu())
    return torch.cat(positions), torch.cat(headings)


def fit(args, checkpoint, train, validation, frame, train_bank, val_bank, device, split_at, fine_tune):
    torch.manual_seed(args.fit_seed)
    generator = torch.Generator().manual_seed(args.fit_seed)
    model = reference_model(checkpoint).to(device)
    head_params = [p for name, p in model.named_parameters() if not name.startswith("backbone.")]
    blocks = model.backbone.encoder.layer[split_at:]
    suffix_params = list(blocks.parameters()) if fine_tune else []
    if fine_tune:
        blocks.requires_grad_(True)
    groups = [{"params": head_params, "lr": args.head_lr}]
    if suffix_params:
        groups.append({"params": suffix_params, "lr": args.backbone_lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=0.001)
    learning_schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    sampler = InterleavedLocationBatchSampler(train, frame, 20, args.fit_batch_size, args.fit_seed, balance_exponent=0.5)
    gps = torch.tensor([frame.encode(sample.gps) for sample in train], dtype=torch.float32, device=device)
    heading = torch.tensor([sample.heading for sample in train], dtype=torch.float32, device=device)
    validation_heading = torch.tensor([sample.heading for sample in validation], dtype=torch.float32)
    zone_ids, covered = zone_targets(gps, model.zone_cells, model.zone_width)
    mode = f"unfreeze-{args.blocks}" if fine_tune else "frozen-control"
    directory = args.output / mode
    directory.mkdir()
    best, history = float("inf"), []
    for epoch in range(1, args.epochs + 1):
        learning_rates = [group["lr"] for group in optimizer.param_groups]
        model.train()
        if fine_tune:
            blocks.train()
        total_loss = 0.0
        for rows in sampler:
            views = torch.randint(len(train_bank), (len(rows),), generator=generator)
            indices = torch.tensor(rows)
            if fine_tune:
                tokens = token_batch(train_bank, views.numpy(), indices.numpy(), device)
                features = encode_suffix(model, tokens, split_at)
            else:
                features = train_bank[views, indices].to(device)
            batch = indices.to(device)
            predictions = model.predict_embeddings(features)
            loss = zone_loss(model, predictions, gps[batch], zone_ids[batch], covered[batch], 0.25, training=True)
            loss = loss + 0.05 * F.mse_loss(predictions["heading"], heading[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([*head_params, *suffix_params], 5, error_if_nonfinite=True)
            optimizer.step()
            total_loss += loss.item() * len(rows)
        learning_schedule.step()
        location, yaw = inference(args, model, val_bank, split_at, device, fine_tune)
        validation_errors = error_summary([distance_m(frame.decode(point), sample.gps)
                                           for point, sample in zip(location.tolist(), validation)])
        metric = validation_errors["mean"]
        angles = error_summary(heading_errors_deg(yaw, validation_heading).tolist())
        history.append({"epoch": epoch, "train_loss": total_loss / sampler.size, "validation_mean_m": metric,
                        "validation_p50_m": validation_errors["p50"], "validation_p90_m": validation_errors["p90"],
                        "validation_heading_deg": angles, "head_lr": learning_rates[0],
                        "backbone_lr": learning_rates[-1] if fine_tune else 0.0})
        print(f"{mode} epoch {epoch}: {metric:.2f} m GPS mean, {angles['mean']:.2f}° heading MAE, "
              f"loss {history[-1]['train_loss']:.4f}", flush=True)
        is_best, selected = metric < best, epoch in args.snapshot_epochs
        if is_best or selected:
            info = {**checkpoint["model_info"], "trainable_parameters": sum(p.numel() for p in [*head_params, *suffix_params]),
                    "fine_tuned_last_blocks": args.blocks if fine_tune else 0}
            saved = {**checkpoint, "epoch": epoch, "model": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                     "model_info": info, "warm_start": str(args.checkpoint), "training_seed": args.fit_seed,
                     "validation": {"location_mean_m": metric, "location_median_m": validation_errors["p50"],
                                    "location_p90_m": validation_errors["p90"], "heading_mae_deg": angles["mean"]},
                     "learning_rates": {"head": args.head_lr, "backbone": args.backbone_lr if fine_tune else 0}}
            if is_best:
                best = metric
                torch.save(saved, directory / "checkpoint.pt")
            if selected:
                torch.save(saved, directory / f"epoch-{epoch:02d}.pt")
        (directory / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    best_checkpoint = torch.load(directory / "checkpoint.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(best_checkpoint["model"])
    return mode, model, best_checkpoint["epoch"], best_checkpoint["model_info"]["trainable_parameters"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_retrieval_arguments(parser)
    parser.add_argument("--deployment-run", type=Path, required=True)
    parser.add_argument("--prefix-cache-dir", type=Path, default=Path("data/.dinov2-block-prefix-cache"))
    parser.add_argument("--device", choices=("mps", "cpu", "cuda"), default="mps")
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--also-cache-for-blocks", nargs="*", type=int, default=(),
                        help="materialize prefixes for these additional unfrozen-block counts in the same pass")
    parser.add_argument("--fine-tune-only", action="store_true", help="skip repeating the frozen-heads control")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--snapshot-epochs", type=int, nargs="*", default=())
    parser.add_argument("--prefix-batch-size", type=int, default=32)
    parser.add_argument("--fit-batch-size", type=int, default=32)
    parser.add_argument("--fit-seed", type=int, default=5190)
    parser.add_argument("--head-lr", type=float, default=0.00015)
    parser.add_argument("--backbone-lr", type=float, default=0.00001)
    args = parser.parse_args()
    if min(args.blocks, args.epochs, args.prefix_batch_size, args.fit_batch_size) < 1 or args.output.exists():
        parser.error("Use positive epoch, block, and batch counts, and a new output directory")
    if any(not 1 <= epoch <= args.epochs for epoch in args.snapshot_epochs):
        parser.error("Snapshot epochs must be within the training schedule")
    protected = args.feature_cache_dir.resolve()
    for path in (args.prefix_cache_dir, args.output):
        if path.resolve().is_relative_to(protected):
            parser.error("The new cache and output must stay outside the existing final-feature cache")
    before = cache_hashes(protected)
    args.output.mkdir(parents=True)
    torch.set_num_threads(4)
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = reference_model(checkpoint).to(device)
    depth = len(model.backbone.encoder.layer)
    split_at = depth - args.blocks
    depths = [split_at, *(depth - blocks for blocks in args.also_cache_for_blocks)]
    if min(depths) < 1 or max(depths) >= depth or model.pooling != "gem-strips" or model.zone_mode != "soft":
        raise ValueError("Expected the soft-zone GeM/strip checkpoint with a nonempty frozen prefix")
    frame = GPSFrame(**checkpoint["gps_frame"])
    training, validation = split_training(read_manifest(args.data_dir / "train.csv", require_heading=True), 0.2, 5, args.seed)
    if [sample.name for sample in validation] != checkpoint["validation_images"]:
        raise ValueError("Validation split does not match the source checkpoint")
    test = read_manifest(args.data_dir / "test.csv", require_heading=False)
    support = Counter(cell(frame.encode(sample.gps), 20 / frame.scale_m) for sample in training)
    # Check the split encoder against the original image-to-GPS forward before caching the training set.
    sample_batch = next(iter(make_loader(validation[:8], frame, SimpleNamespace(batch_size=8, workers=0, seed=args.seed), device)))
    images = sample_batch["image"].to(device)
    with torch.no_grad():
        expected = model.encode(images)
        actual = encode_suffix(model, encode_prefix(model.backbone, images, split_at), split_at)
        torch.testing.assert_close(actual, expected, rtol=0.001, atol=0.001)
    print(f"Verified the split encoder on {device}; caching {split_at} frozen blocks", flush=True)
    banks = {split: prefix_feature_banks(args, model, samples, frame, device, split, depths)[split_at]
             for split, samples in (("training", training), ("validation", validation), ("test", test))}
    frozen = {split: make_frozen_features(args, model, bank, split_at, device) for split, bank in banks.items()
              if split != "training" or not args.fine_tune_only}
    rows, evaluation = [], {}
    for split, samples in (("validation", validation), ("test", test)):
        approximate, heading = inference(args, model, frozen[split], split_at, device, False)
        saved = read_predictions(args.deployment_run / f"{split}_predictions.csv", samples)
        neural = read_predictions(args.checkpoint.parent / f"{split}_predictions.csv", samples)
        original, deployed = encode_predictions(neural, frame), encode_predictions(saved, frame)
        discrepancy = (original - approximate).norm(dim=-1) * frame.scale_m
        if discrepancy.max() > 0.5:
            raise ValueError(f"Cached prefix changed original GPS by {discrepancy.max():.3f} m")
        print(f"{split}: cached-prefix GPS matched original within {discrepancy.max():.3f} m", flush=True)
        weights = torch.tensor([float(row["retrieval_weight"]) for row in saved], dtype=torch.float64)
        tail = sorted(range(len(saved)), key=lambda i: float(saved[i]["error_m"]))[-60:] if split == "validation" else []
        evaluation[split] = samples, original, deployed, weights, tail
        metrics, predictions = output_rows("incumbent", "deployed", split, samples, frame, original, heading, original,
                                           deployed, weights, support, tail)
        rows.extend(metrics)
        for stage, values in predictions.items():
            write_predictions(args.output / f"{split}_{stage}_incumbent.csv", values)
    report = {}
    variants = [(True, banks)] if args.fine_tune_only else [(False, frozen), (True, banks)]
    for fine_tune, source in variants:
        mode, trained, epoch, count = fit(args, checkpoint, training, validation, frame, source["training"],
                                          source["validation"], device, split_at, fine_tune)
        report[mode] = {"best_epoch": epoch, "trainable_parameters": count}
        for split, (samples, baseline, deployed, weights, tail) in evaluation.items():
            prediction, heading = inference(args, trained, source[split], split_at, device, fine_tune)
            metrics, predictions = output_rows(mode, args.fit_seed, split, samples, frame, prediction, heading, baseline,
                                               deployed, weights, support, tail)
            rows.extend(metrics)
            for stage, values in predictions.items():
                write_predictions(args.output / mode / f"{split}_{stage}.csv", values)
        save_csv(args.output / "summary.csv", rows)
    after = cache_hashes(protected)
    if before != after:
        raise ValueError("An existing final-feature cache changed during the experiment")
    report["protected_feature_cache_sha256"] = before
    report["prefix_cache_dir"] = str(args.prefix_cache_dir)
    (args.output / "details.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Verified all {len(before)} existing final-feature files are byte-for-byte unchanged", flush=True)


if __name__ == "__main__":
    main()
