"""Encode and reuse frozen DINOv2 image features without caching labels."""

from contextlib import nullcontext
from hashlib import file_digest, sha256
from importlib.metadata import version
import inspect
import json
from pathlib import Path
import pickle
from tempfile import NamedTemporaryFile

import torch
from torch.utils.data import DataLoader, Dataset

from .data import ImageGPSDataset, ImageTransform


class EmbeddingDataset(Dataset):
    def __init__(self, image_dataset, embeddings, seed):
        self.targets = [image_dataset.target(index) for index in range(len(image_dataset))]
        self.embeddings = embeddings
        self.view_generator = None if seed is None else torch.Generator().manual_seed(seed)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        views = self.embeddings[:, index]
        view = torch.randint(len(views), (), generator=self.view_generator).item() if len(views) > 1 else 0
        return {**self.targets[index], "embedding": views[view]}


def cache_path(model, loaders, args, device, split):
    settings = {
        "format": 1,
        "split": split,
        "model": model.backbone.config.to_dict(),
        "pooling": model.pooling,
        "contiguous_pooling": model.contiguous_pooling,
        "device": str(device),
        "batch_size": args.batch_size,
        "workers": args.workers,
        "seed": args.seed if len(loaders) > 1 else None,
        "views": [loader.dataset.transform.jitter is not None for loader in loaders],
        "dependencies": {name: version(name) for name in ("torch", "torchvision", "transformers", "Pillow")},
    }
    digest = sha256(json.dumps(settings, sort_keys=True).encode())
    digest.update(inspect.getsource(type(model).encode).encode())
    digest.update(inspect.getsource(ImageTransform).encode())
    digest.update(inspect.getsource(ImageGPSDataset.__getitem__).encode())
    for name, tensor in model.backbone.state_dict().items():
        digest.update(name.encode())
        values = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        digest.update(values.numpy())
    for sample in loaders[0].dataset.samples:
        digest.update(sample.name.encode())
        with sample.image.open("rb") as image:
            digest.update(file_digest(image, "sha256").digest())
    return args.feature_cache_dir / f"{split}-{digest.hexdigest()}.pt"


def encode_views(model, loaders, args, device, split):
    dataset = loaders[0].dataset
    index = {sample.name: number for number, sample in enumerate(dataset.samples)}
    views = []
    model.eval()
    # With a disk cache, a hit and a miss must leave the training RNG in the same state.
    cache_enabled = args.feature_cache_dir is not None
    with torch.random.fork_rng(devices=[]) if cache_enabled else nullcontext():
        if cache_enabled:
            torch.default_generator.manual_seed(args.seed)
        for view, loader in enumerate(loaders, start=1):
            batches = []
            indices = []
            for batch in loader:
                batches.append(model.encode(batch["image"].to(device)).cpu())
                indices.extend(index[name] for name in batch["name"])
            embeddings = torch.cat(batches)
            views.append(embeddings[torch.argsort(torch.tensor(indices))])
            print(f"Encoded {split} view {view}/{len(loaders)} ({len(dataset)} images)", flush=True)
    return torch.stack(views)


def load_or_encode(model, loaders, args, device, split):
    if args.feature_cache_dir is None:
        return encode_views(model, loaders, args, device, split)
    path = cache_path(model, loaders, args, device, split)
    if path.is_file():
        try:
            embeddings = torch.load(path, map_location="cpu", weights_only=True)
            width = model.hidden_size * (5 if model.pooling == "quadrants" else 6)
            shape = (len(loaders), len(loaders[0].dataset), width)
            if isinstance(embeddings, torch.Tensor) and embeddings.shape == shape:
                print(f"Reused {split} DINOv2 features from {path}", flush=True)
                return embeddings
        except (OSError, RuntimeError, ValueError, EOFError, pickle.UnpicklingError):
            pass
        print(f"Rebuilding unreadable or incompatible cache {path}", flush=True)

    embeddings = encode_views(model, loaders, args, device, split)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as temporary:
        staged = Path(temporary.name)
    try:
        torch.save(embeddings, staged)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)
    print(f"Saved {split} DINOv2 features to {path}", flush=True)
    return embeddings


def cached_loader(dataset, embeddings, args, *, training):
    return DataLoader(
        EmbeddingDataset(dataset, embeddings, args.seed if args.feature_cache_dir is not None else None),
        batch_size=args.batch_size,
        shuffle=training,
        generator=torch.Generator().manual_seed(args.seed) if training else None,
    )


def embedding_loader(model, loaders, args, device, *, split):
    embeddings = load_or_encode(model, loaders, args, device, split)
    return cached_loader(loaders[0].dataset, embeddings, args, training=split == "training")


def embedding_subset_loaders(model, source_loaders, train_loader, val_loader, args, device):
    """Select fold images from the source feature bank with fresh fold targets."""
    source_indices = {sample.image: i for i, sample in enumerate(source_loaders[0].dataset.samples)}
    try:
        train_indices = [source_indices[sample.image] for sample in train_loader.dataset.samples]
    except KeyError as error:
        raise ValueError(f"Fold image {error.args[0]} is outside the source training pool") from error
    embeddings = load_or_encode(model, source_loaders, args, device, "training")
    train_cached = cached_loader(train_loader.dataset, embeddings[:, train_indices], args, training=True)
    if all(sample.image in source_indices for sample in val_loader.dataset.samples):
        val_indices = [source_indices[sample.image] for sample in val_loader.dataset.samples]
        print("Reusing source training embeddings for this fold, with clean views for validation", flush=True)
        return train_cached, cached_loader(val_loader.dataset, embeddings[:1, val_indices], args, training=False)
    # The fold keeps the original validation split (e.g. training photos removed from the fold):
    # reuse its own validation cache instead of the training pool.
    print("Reusing source training embeddings for this fold; validation uses its own cache", flush=True)
    return train_cached, embedding_loader(model, (val_loader,), args, device, split="validation")
