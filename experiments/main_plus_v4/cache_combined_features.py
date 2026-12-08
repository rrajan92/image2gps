"""Cache clean DINOv2-S patch regions and frozen SALAD features in one pass over the images.

Rows follow the fixed-split manifest order used by the rest of the repo. Per split the file stores
  dino:          [CLS | 4 strips | GeM | 4x4 regions] from the frozen DINOv2-S encoder (22 x 384, float32),
                 the same layout as PatchFeatureDinov2ImageGPSModel.encode,
  salad:         the official SALAD descriptor (8448, float16), as scripts/cache_salad_features.py,
  salad_pooled:  [CLS | 4 strips | GeM] of the ViT-B/14 tokens (6 x 768, float16),
  salad_patches: 4x4 average-pooled ViT-B/14 regions (16 x 768, float16),
plus labels for analysis. Preprocessing is the trainer's clean ImageTransform.
"""

import argparse
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from image2gps.data import GPSFrame, ImageGPSDataset, read_manifest, split_training
from scripts.cache_salad_features import load_salad
from scripts.run_patch_reranking import patch_feature_model
from submission.verify_submission import reference_model


@torch.inference_mode()
def encode(dino, backbone, aggregator, samples, workers, batch_size):
    loader = DataLoader(ImageGPSDataset(samples, GPSFrame(0.0, 0.0, 1.0), augment=False),
                        batch_size=batch_size, num_workers=workers, shuffle=False)
    out = {key: [] for key in ("dino", "salad", "salad_pooled", "salad_patches")}
    start = time.time()
    for step, batch in enumerate(loader):
        images = batch["image"]
        out["dino"].append(dino.encode(images))
        tokens = backbone.forward_features(images)
        cls = tokens["x_norm_clstoken"]
        patches = tokens["x_norm_patchtokens"].reshape(-1, 16, 16, 768).permute(0, 3, 1, 2).contiguous()
        out["salad"].append(aggregator((patches, cls)).half())
        strips = F.adaptive_avg_pool2d(patches, (1, 4)).flatten(1)
        gem = F.layer_norm(F.softplus(patches).pow(3).mean(dim=(2, 3)).pow(1 / 3), (768,))
        out["salad_pooled"].append(torch.cat((cls, strips, gem), dim=1).half())
        out["salad_patches"].append(F.adaptive_avg_pool2d(patches, (4, 4)).flatten(2).transpose(1, 2).half())
        if step % 10 == 0:
            done = min((step + 1) * batch_size, len(samples))
            print(f"  {done}/{len(samples)} images, {time.time() - start:.0f} s", flush=True)
    return {key: torch.cat(value) for key, value in out.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="any DINOv2-S gem-strips checkpoint")
    parser.add_argument("--salad-weights", type=Path, required=True)
    parser.add_argument("--salad-source", type=Path, required=True)
    parser.add_argument("--dinov2-source", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed-session-holdout"))
    parser.add_argument("--output", type=Path, default=Path("data/.combined-features"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--splits", nargs="+", default=("test", "validation", "training"))
    args = parser.parse_args()
    torch.set_num_threads(8)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    dino = patch_feature_model(reference_model(checkpoint)).eval()
    backbone, aggregator = load_salad(args)
    train, validation = split_training(read_manifest(args.data_dir / "train.csv", require_heading=True), 0.2, 5, 5190)
    if [sample.name for sample in validation] != checkpoint["validation_images"]:
        raise ValueError("Validation split differs from the checkpoint")
    test = read_manifest(args.data_dir / "test.csv", require_heading=False)
    folds = {"training": train, "validation": validation, "test": test}
    args.output.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        samples = folds[split]
        print(f"Encoding {split} ({len(samples)} images)", flush=True)
        result = encode(dino, backbone, aggregator, samples, args.workers, args.batch_size)
        if any(not torch.isfinite(value.float()).all() for value in result.values()):
            raise ValueError(f"Non-finite features in {split}")
        result.update(
            images=[sample.name for sample in samples],
            gps=torch.tensor([sample.gps for sample in samples], dtype=torch.float64),
            heading=torch.tensor([sample.heading or (0.0, 0.0) for sample in samples], dtype=torch.float32),
            recording=[sample.recording for sample in samples],
            is_video_frame=torch.tensor([sample.is_video_frame for sample in samples]),
        )
        torch.save(result, args.output / f"{split}.pt")
        print(f"Saved {split}: " + ", ".join(f"{k} {tuple(v.shape)}" for k, v in result.items()
                                              if isinstance(v, torch.Tensor)), flush=True)


if __name__ == "__main__":
    main()
