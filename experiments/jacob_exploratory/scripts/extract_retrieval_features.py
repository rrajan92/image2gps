"""Encode clean (un-augmented) frozen DINOv2-small features for k-NN retrieval.

Uses the repo's own preprocessing (ImageTransform) and Dinov2ImageGPSModel.encode,
so each row is [CLS (384) | 4 horizontal strips (4x384) | GeM (384)], identical to
the clean view the trainer caches. Labels are stored only for analysis; retrieval
at inference uses the training-fold labels alone.
"""

import argparse
from pathlib import Path
import time

import torch
from torch.utils.data import DataLoader

from image2gps.data import GPSFrame, ImageGPSDataset, read_manifest, split_training
from image2gps.model import Dinov2ImageGPSModel


def encode(model, samples, workers, batch_size):
    dataset = ImageGPSDataset(samples, GPSFrame(0.0, 0.0, 1.0), augment=False)
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=workers, shuffle=False)
    chunks, start = [], time.time()
    with torch.inference_mode():
        for step, batch in enumerate(loader):
            chunks.append(model.encode(batch["image"]))
            if step % 20 == 0:
                done = min((step + 1) * batch_size, len(dataset))
                print(f"  {done}/{len(dataset)} images, {time.time() - start:.0f} s", flush=True)
    return torch.cat(chunks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed-session-holdout"))
    parser.add_argument("--output", type=Path, default=Path("data/.retrieval-features"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--splits", nargs="+", default=("validation", "test", "train"))
    args = parser.parse_args()

    torch.manual_seed(5190)
    samples = read_manifest(args.data_dir / "train.csv", require_heading=True)
    training, validation = split_training(samples, 0.2, 5.0, 5190)
    test = read_manifest(args.data_dir / "test.csv", require_heading=False)
    folds = {"train": training, "validation": validation, "test": test}
    print({name: len(fold) for name, fold in folds.items()}, flush=True)

    model = Dinov2ImageGPSModel(pooling="gem-strips", contiguous_pooling=True).eval()
    args.output.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        fold = folds[split]
        print(f"Encoding {split}", flush=True)
        features = encode(model, fold, args.workers, args.batch_size)
        torch.save({
            "names": [s.name for s in fold],
            "gps": torch.tensor([s.gps for s in fold], dtype=torch.float64),
            "heading": torch.tensor([s.heading or (0.0, 0.0) for s in fold], dtype=torch.float32),
            "recording": [s.recording for s in fold],
            "is_video_frame": torch.tensor([s.is_video_frame for s in fold]),
            "features": features,
        }, args.output / f"{split}.pt")
        print(f"Saved {split}: {tuple(features.shape)}", flush=True)


if __name__ == "__main__":
    main()
