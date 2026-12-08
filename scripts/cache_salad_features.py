"""Cache frozen official SALAD descriptors and DINOv2 features at 224 pixels."""

import argparse
from hashlib import file_digest, sha256
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile

import torch
from torch.nn import functional as F

from image2gps.data import GPSFrame, read_manifest, split_training
from image2gps.train import make_loader
from scripts.run_heading_retrieval import add_retrieval_arguments
from submission.export_submission import import_file


def load_salad(args):
    weights = torch.load(args.salad_weights, map_location="cpu", weights_only=True)
    backbone = torch.hub.load(str(args.dinov2_source.resolve()), "dinov2_vitb14", source="local", pretrained=False)
    backbone.load_state_dict({key.removeprefix("backbone.model."): value for key, value in weights.items()
                              if key.startswith("backbone.model.")}, strict=True)
    source = import_file(args.salad_source / "models" / "aggregators" / "salad.py", "_official_salad_aggregator")
    aggregator = source.SALAD(num_channels=768, num_clusters=64, cluster_dim=128, token_dim=256)
    aggregator.load_state_dict({key.removeprefix("aggregator."): value for key, value in weights.items()
                                if key.startswith("aggregator.")}, strict=True)
    return backbone.eval(), aggregator.eval()


def cache_identity(args):
    with args.salad_weights.open("rb") as file:
        weight_hash = file_digest(file, "sha256").hexdigest()
    return {"format": 1, "weights_sha256": weight_hash, "input": "image2gps-224-padded-imagenet", "device": args.device,
            **{f"{name}_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()
               for name, path in (("salad", args.salad_source), ("dinov2", args.dinov2_source))},
            "versions": {package: version(package) for package in ("torch", "torchvision", "Pillow")}}


def cache_path(cache_dir, identity, split, samples):
    digest = sha256(json.dumps(identity, sort_keys=True).encode())
    for sample in samples:
        digest.update(sample.name.encode())
        with sample.image.open("rb") as file:
            digest.update(file_digest(file, "sha256").digest())
    return cache_dir / f"{split}-{digest.hexdigest()}.pt"


@torch.inference_mode()
def encode_split(backbone, aggregator, loader, device):
    names, descriptors, pooled, regions = [], [], [], []
    for batch in loader:
        images = batch["image"].to(device)
        tokens = backbone.forward_features(images)
        cls = tokens["x_norm_clstoken"]
        patches = tokens["x_norm_patchtokens"].reshape(-1, 16, 16, 768).permute(0, 3, 1, 2).contiguous()
        descriptor = aggregator((patches, cls))
        strips = F.adaptive_avg_pool2d(patches, (1, 4)).flatten(1)
        gem = F.layer_norm(F.softplus(patches).pow(3).mean(dim=(2, 3)).pow(1 / 3), (768,))
        descriptors.append(descriptor.to(device="cpu", dtype=torch.float16))
        pooled.append(torch.cat((cls, strips, gem), dim=1).to(device="cpu", dtype=torch.float16))
        regions.append(F.adaptive_avg_pool2d(patches, (4, 4)).flatten(2).transpose(1, 2).to(device="cpu", dtype=torch.float16))
        previous = len(names)
        names.extend(batch["name"])
        if len(names) == len(loader.dataset) or len(names) // 512 > previous // 512:
            print(f"Encoded {len(names)}/{len(loader.dataset)} images", flush=True)
    result = {"images": names, "descriptor": torch.cat(descriptors), "pooled": torch.cat(pooled), "patches": torch.cat(regions)}
    if any(not torch.isfinite(value).all() for value in result.values() if isinstance(value, torch.Tensor)):
        raise ValueError("Non-finite SALAD features")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_retrieval_arguments(parser)
    parser.add_argument("--salad-weights", type=Path, required=True)
    parser.add_argument("--salad-source", type=Path, required=True)
    parser.add_argument("--dinov2-source", type=Path, required=True)
    parser.add_argument("--salad-cache-dir", type=Path, default=Path("data/.salad-features"))
    parser.add_argument("--device", choices=("mps", "cpu", "cuda"), default="mps")
    args = parser.parse_args()
    if any(path.resolve().is_relative_to(args.feature_cache_dir.resolve()) for path in (args.salad_cache_dir, args.output)):
        parser.error("SALAD output and features must stay outside the original DINOv2 cache")
    if args.output.exists():
        parser.error("Choose a new output directory")
    torch.set_num_threads(4)
    start = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    frame = GPSFrame(**start["gps_frame"])
    train, val = split_training(read_manifest(args.data_dir / "train.csv", require_heading=True), 0.2, 5, args.seed)
    if [sample.name for sample in val] != start["validation_images"]:
        raise ValueError("Validation split differs from the comparison checkpoint")
    test = read_manifest(args.data_dir / "test.csv", require_heading=False)
    device = torch.device(args.device)
    identity = cache_identity(args)
    artifact = {"identity": identity, "splits": {}}
    encoder = None
    for split, samples in (("training", train), ("validation", val), ("test", test)):
        path = cache_path(args.salad_cache_dir, identity, split, samples)
        if path.is_file():
            print(f"Reused SALAD {split} cache", flush=True)
        else:
            if encoder is None:
                encoder = tuple(module.to(device) for module in load_salad(args))
            print(f"Encoding {split} with official SALAD weights", flush=True)
            result = encode_split(*encoder, make_loader(samples, frame, args, device), device)
            if result["images"] != [sample.name for sample in samples]:
                raise ValueError("Encoded images out of manifest order")
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as file:
                temporary = Path(file.name)
            try:
                torch.save(result, temporary)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        artifact["splits"][split] = str(path.resolve())
    args.output.mkdir(parents=True)
    (args.output / "features.json").write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    print(f"SALAD feature manifest saved in {args.output}", flush=True)


if __name__ == "__main__":
    main()
