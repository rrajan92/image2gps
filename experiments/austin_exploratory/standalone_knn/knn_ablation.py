"""Standalone kNN experiment. Run from the image2gps repository root."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np

KS = (1, 2, 3, 5, 10, 15, 25, 50, 75, 100)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def normalize(x):
    x = np.asarray(x, dtype=np.float64)
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(x).all() or np.any(norms < 1e-12):
        raise ValueError("Nonfinite or zero embedding.")
    return x / norms


def neighbors(query, database, k):
    # Squared Euclidean distance between unit vectors.
    squared = np.maximum(0.0, 2.0 - 2.0 * (query @ database.T))
    # Stable sorting breaks ties by training-image index.
    ids = np.argsort(squared, axis=1, kind="stable")[:, :k]
    distances = np.sqrt(np.take_along_axis(squared, ids, axis=1))
    return ids, distances


def average_locations(ids, distances, positions, method):
    if method == "uniform":
        weights = np.ones_like(distances)
    elif method == "weighted":
        weights = 1.0 / (distances + 1e-8)
        exact = distances <= 1e-7
        rows = exact.any(axis=1)
        weights[rows] = exact[rows].astype(float)
    else:
        raise ValueError(method)

    weights /= weights.sum(axis=1, keepdims=True)
    return np.sum(positions[ids] * weights[:, :, None], axis=1)


def metrics(errors):
    errors = np.asarray(errors, dtype=float)
    return {
        "n": len(errors),
        "mean_m": float(errors.mean()),
        "median_m": float(np.median(errors)),
        "std_m": float(errors.std(ddof=0)),
        "p90_m": float(np.percentile(errors, 90)),
        "within_10m_pct": float(100 * (errors <= 10).mean()),
        "within_25m_pct": float(100 * (errors <= 25).mean()),
        "within_50m_pct": float(100 * (errors <= 50).mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--benchmark-images", type=int, default=64)
    parser.add_argument("--benchmark-repeats", type=int, default=3)
    args = parser.parse_args()

    if min(
        args.batch_size,
        args.benchmark_images,
        args.benchmark_repeats,
    ) < 1:
        parser.error("Batch size and benchmark counts must be positive.")

    root = Path.cwd()
    if not (root / "image2gps/model.py").is_file():
        parser.error("Run from the image2gps repository root.")

    sys.path.insert(0, str(root))

    import torch
    from torch.utils.data import DataLoader
    import torchvision
    import transformers
    from image2gps.data import (
        GPSFrame,
        ImageGPSDataset,
        distance_m,
        read_manifest,
    )
    from image2gps.model import Dinov2ImageGPSModel

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA unavailable. Fix the GPU installation or explicitly "
            "use --device cpu."
        )

    device = torch.device(args.device)
    torch.manual_seed(5190)

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    samples = read_manifest(
        args.data_dir / "train.csv",
        require_heading=True,
    )
    if any(s.split not in ("train", "validation") for s in samples):
        raise ValueError(
            "Every usable sample must have an explicit train/validation split."
        )

    training = [s for s in samples if s.split == "train"]
    validation = [s for s in samples if s.split == "validation"]

    if (len(training), len(validation)) != (5923, 584):
        raise ValueError(
            f"Unexpected split counts: {len(training)}, {len(validation)}"
        )

    if (
        {s.image.resolve() for s in training}
        & {s.image.resolve() for s in validation}
    ):
        raise ValueError("Training/validation image paths overlap.")

    checkpoint = torch.load(
        args.checkpoint,
        map_location="cpu",
        weights_only=True,
    )
    info = checkpoint["model_info"]

    if (
        info.get("backbone") != "dinov2-small"
        or info.get("dino_pooling") != "gem-strips"
    ):
        raise ValueError(
            "This experiment requires the DINOv2-small "
            "gem-strips baseline checkpoint."
        )

    saved_val = checkpoint.get("validation_images", [])
    if (
        len(saved_val) != len(validation)
        or set(saved_val) != {s.name for s in validation}
    ):
        raise ValueError(
            "Checkpoint validation membership differs from this dataset. "
            "Do not compare these runs."
        )

    frame = GPSFrame.fit(training)
    model_frame = GPSFrame(**checkpoint["gps_frame"])

    if not np.allclose(
        [frame.latitude, frame.longitude, frame.scale_m],
        [
            model_frame.latitude,
            model_frame.longitude,
            model_frame.scale_m,
        ],
        rtol=1e-8,
        atol=1e-7,
    ):
        raise ValueError(
            "Checkpoint GPS frame differs from this training fold."
        )

    print("Checking image contents and cache fingerprint...", flush=True)
    inventory = []
    for i, sample in enumerate(training + validation):
        inventory.append({
            "image": sample.name,
            "split": sample.split,
            "sha256": sha(sample.image),
        })
        if (i + 1) % 1000 == 0:
            print(f"  hashed {i + 1}/{len(samples)} images", flush=True)

    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"

    specification = {
        "version": 1,
        "script_sha256": sha(__file__),
        "checkpoint_sha256": sha(args.checkpoint),
        "manifest_sha256": sha(args.data_dir / "train.csv"),
        "image_inventory": inventory,
        "sources": {
            name: sha(root / "image2gps" / name)
            for name in ["model.py", "data.py"]
        },
        "model_info": info,
        "feature": "model.encode: CLS + four strips + GeM",
        "normalization": "L2, full concatenated vector",
        "distance": "Euclidean on L2-normalized embeddings",
        "weighting": (
            "1/(distance+1e-8); if distance<=1e-7, "
            "average only those matches"
        ),
        "ks": list(KS),
        "device": str(device),
        "batch_size": args.batch_size,
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "transformers": str(transformers.__version__),
        "numpy": np.__version__,
    }
    fingerprint = hashlib.sha256(
        json.dumps(specification, sort_keys=True).encode()
    ).hexdigest()

    out = args.output
    if not out.resolve().is_relative_to((root / "runs").resolve()):
        raise ValueError(
            "--output must be under this repository's runs/ directory."
        )
    out.mkdir(parents=True, exist_ok=True)

    metadata_file = out / "metadata.json"
    if metadata_file.exists():
        old = json.loads(metadata_file.read_text(encoding="utf-8"))
        if old["fingerprint"] != fingerprint:
            raise ValueError(
                "Cache configuration changed. Choose a new --output directory."
            )
    elif any(out.iterdir()):
        raise ValueError(
            "Output contains unrelated files. Choose an empty directory."
        )

    write_json(metadata_file, {
        "fingerprint": fingerprint,
        "git_commit": commit,
        "platform": platform.platform(),
        "specification": specification,
    })

    model = Dinov2ImageGPSModel(
        config=info["backbone_config"],
        pooling=info["dino_pooling"],
        contiguous_pooling=info.get("contiguous_pooling", False),
    )
    model.load_state_dict(checkpoint["model"], strict=True)
    model.requires_grad_(False).to(device).eval()

    gpu = torch.cuda.get_device_name() if device.type == "cuda" else "none"
    print(f"Device: {device}; GPU: {gpu}", flush=True)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    @torch.inference_mode()
    def encode_split(name, fold):
        cache = out / f"{name}_features.npy"
        if cache.exists():
            x = np.load(cache, allow_pickle=False)
            if len(x) != len(fold) or not np.isfinite(x).all():
                raise ValueError(f"Invalid cache: {cache}")
            print(f"Reusing {name} embeddings", flush=True)
            return x

        loader = DataLoader(
            ImageGPSDataset(fold, frame, augment=False),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
        )
        chunks = []
        for i, batch in enumerate(loader):
            embedding = model.encode(batch["image"].to(device))
            chunks.append(embedding.cpu().numpy())

            if i % 20 == 0:
                count = min((i + 1) * args.batch_size, len(fold))
                print(f"{name}: {count}/{len(fold)}", flush=True)

        x = np.concatenate(chunks)
        temporary = out / f"{name}_features.partial"
        with temporary.open("wb") as f:
            np.save(f, x, allow_pickle=False)
        temporary.replace(cache)
        return x

    train_raw = encode_split("train", training)
    val_raw = encode_split("validation", validation)
    database = normalize(train_raw)
    query = normalize(val_raw)

    neighbor_file = out / "neighbors_top100.npz"
    if neighbor_file.exists():
        with np.load(neighbor_file, allow_pickle=False) as z:
            ids = z["indices"]
            distances = z["distances"]
    else:
        id_parts, distance_parts = [], []
        for start in range(0, len(query), 32):
            ix, ds = neighbors(query[start:start + 32], database, 100)
            id_parts.append(ix)
            distance_parts.append(ds)

        ids = np.concatenate(id_parts)
        distances = np.concatenate(distance_parts)
        np.savez(neighbor_file, indices=ids, distances=distances)

    if ids.shape != (584, 100) or distances.shape != ids.shape:
        raise ValueError("Invalid neighbor cache.")

    positions = np.array(
        [frame.encode(s.gps) for s in training],
        dtype=float,
    )

    def session(sample):
        parts = sample.name.replace("\\", "/").split("/")
        return next(
            (part for part in parts if part.startswith("2026-")),
            sample.recording,
        )

    groups = np.array([session(s) for s in validation])

    for filename, fold in [
        ("train_index.csv", training),
        ("validation_index.csv", validation),
    ]:
        write_csv(out / filename, [
            {
                "index": i,
                "image": s.name,
                "recording": s.recording,
                "latitude": s.gps[0],
                "longitude": s.gps[1],
            }
            for i, s in enumerate(fold)
        ])

    write_csv(out / "neighbors_top100.csv", [
        {
            "query": validation[i].name,
            "rank": j + 1,
            "neighbor": training[int(ids[i, j])].name,
            "recording": training[int(ids[i, j])].recording,
            "feature_distance": float(distances[i, j]),
        }
        for i in range(len(validation))
        for j in range(100)
    ])

    session_rows = []
    error_arrays = {}

    def evaluate(label, xy, gps_frame):
        predicted = [gps_frame.decode(tuple(v)) for v in xy]
        errors = np.array([
            distance_m(gps, s.gps)
            for gps, s in zip(predicted, validation)
        ])
        error_arrays[label] = errors

        write_csv(out / f"predictions_{label}.csv", [
            {
                "image": s.name,
                "recording": s.recording,
                "latitude": s.gps[0],
                "longitude": s.gps[1],
                "predicted_latitude": gps[0],
                "predicted_longitude": gps[1],
                "error_m": float(error),
            }
            for s, gps, error in zip(validation, predicted, errors)
        ])

        for group in sorted(set(groups)):
            session_rows.append({
                "model": label,
                "session": group,
                **metrics(errors[groups == group]),
            })
        return {"model": label, **metrics(errors)}

    rows = []
    for method in ["uniform", "weighted"]:
        for k in KS:
            xy = average_locations(
                ids[:, :k], distances[:, :k], positions, method
            )
            row = {
                "method": method,
                "k": k,
                **evaluate(f"{method}_k{k}", xy, frame),
            }
            rows.append(row)
            print(
                f"{method:8} k={k:3} "
                f"mean={row['mean_m']:.3f} "
                f"median={row['median_m']:.3f}",
                flush=True,
            )

    np.testing.assert_allclose(
        average_locations(
            ids[:, :1], distances[:, :1], positions, "uniform"
        ),
        average_locations(
            ids[:, :1], distances[:, :1], positions, "weighted"
        ),
        atol=1e-12,
    )

    with torch.inference_mode():
        baseline_chunks = []
        for i in range(0, len(validation), args.batch_size):
            embedding = torch.from_numpy(
                val_raw[i:i + args.batch_size]
            ).to(device)
            output = model.predict_embeddings(
                embedding, include_heading=False
            )
            baseline_chunks.append(output["position"].cpu().numpy())
        baseline_xy = np.concatenate(baseline_chunks)

    baseline = evaluate("learned_baseline", baseline_xy, model_frame)
    write_csv(out / "results.csv", rows)
    write_csv(out / "session_results.csv", session_rows)
    write_json(out / "baseline.json", baseline)

    winners = [
        min(
            (r for r in rows if r["method"] == method),
            key=lambda r: (r["mean_m"], r["k"]),
        )
        for method in ["uniform", "weighted"]
    ]
    write_json(out / "selection.json", {
        "winners": winners,
        "overall": min(winners, key=lambda r: r["mean_m"]),
    })

    examples = []
    for winner in winners:
        label = winner["model"]
        ordered = np.argsort(error_arrays[label], kind="stable")
        for category, selected in [
            ("best", ordered[:3]),
            ("worst", ordered[-3:][::-1]),
        ]:
            for i in selected:
                for j in range(min(5, winner["k"])):
                    neighbor = training[int(ids[i, j])]
                    examples.append({
                        "model": label,
                        "category": category,
                        "query": validation[i].name,
                        "query_error_m": float(error_arrays[label][i]),
                        "rank": j + 1,
                        "neighbor": neighbor.name,
                        "neighbor_recording": neighbor.recording,
                        "feature_distance": float(distances[i, j]),
                    })
    write_csv(out / "neighbor_examples.csv", examples)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        1, 2, figsize=(11, 4), constrained_layout=True
    )
    for ax, metric, title in zip(
        axes, ["mean_m", "median_m"], ["Mean error", "Median error"]
    ):
        for method in ["uniform", "weighted"]:
            subset = [r for r in rows if r["method"] == method]
            ax.plot(
                KS,
                [r[metric] for r in subset],
                marker="o",
                label=method,
            )
        ax.axhline(
            baseline[metric],
            linestyle="--",
            color="gray",
            label="Learned baseline",
        )
        ax.set(
            xscale="log",
            xlabel="k (log scale)",
            ylabel="GPS error (m)",
            title=title,
        )
        ax.set_xticks(KS, labels=[str(k) for k in KS])
        ax.grid(alpha=0.25)
        ax.legend()

    fig.savefig(out / "error_vs_k.png", dpi=180)
    plt.close(fig)

    # Actual batch-1 inference: no cached query features.
    benchmark_indices = np.random.default_rng(5190).permutation(
        len(validation)
    )[:args.benchmark_images]
    dataset = ImageGPSDataset(validation, frame, augment=False)

    @torch.inference_mode()
    def infer(index, method, k):
        image = dataset[int(index)]["image"].unsqueeze(0).to(device)
        embedding = model.encode(image)

        if method == "baseline":
            xy = model.predict_embeddings(
                embedding, include_heading=False
            )["position"].cpu().numpy()
            return model_frame.decode(tuple(xy[0]))

        q = normalize(embedding.cpu().numpy())
        ix, ds = neighbors(q, database, k)
        xy = average_locations(ix, ds, positions, method)
        return frame.decode(tuple(xy[0]))

    benchmarks = []
    configurations = [("baseline", 0)] + [
        (r["method"], r["k"]) for r in winners
    ]

    for method, k in configurations:
        print(
            f"Benchmarking {method}, k={k} (batch 1)...",
            flush=True,
        )
        for index in benchmark_indices[:3]:
            infer(index, method, k)
        sync()

        times = []
        for repeat in range(args.benchmark_repeats):
            for index in benchmark_indices:
                sync()
                start = time.perf_counter()
                infer(index, method, k)
                sync()
                times.append(1000 * (time.perf_counter() - start))

        benchmarks.append({
            "method": method,
            "k": k,
            "device": str(device),
            "batch_size": 1,
            "images": len(benchmark_indices),
            "repeats": args.benchmark_repeats,
            "mean_ms": float(np.mean(times)),
            "median_ms": float(np.median(times)),
            "p90_ms": float(np.percentile(times, 90)),
        })

    write_csv(out / "benchmark.csv", benchmarks)
    write_json(out / "benchmark_protocol.json", {
        "validation_indices": benchmark_indices.tolist(),
        "cpu_threads": torch.get_num_threads(),
        "gpu": gpu,
        "includes": (
            "Image loading/preprocessing, encoding, transfer to CPU, "
            "retrieval, averaging, GPS decode"
        ),
        "excludes": (
            "Startup, model/database loading; database resident in RAM; "
            "OS file cache warmed"
        ),
        "retrieval": (
            "Exact float64 CPU matrix multiplication and stable full sort"
        ),
    })

    print(f"\nLearned baseline mean: {baseline['mean_m']:.3f} m")
    print("Winners:", [
        (r["method"], r["k"], round(r["mean_m"], 3))
        for r in winners
    ])
    print(f"DONE: {out.resolve()}")


if __name__ == "__main__":
    main()