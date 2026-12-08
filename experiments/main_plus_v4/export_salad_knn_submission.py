"""Build and verify the one-backbone SALAD k-NN bundle (main's SALAD encoder + v4's lookup design).

  model.py    native ViT-B/14 + SALAD aggregation + main's SALAD heads + heading network + k-NN lookup
  preprocess.py  the repo's standard 224 px preprocessing
  model.pt    float16 backbone, PCA-reduced float16 reference descriptors, small float32 heads

The SALAD heads (fixed 20 epochs, no checkpoint selection) and the heading network are trained on the training
split only. --database-splits training gives the validation-check bundle; add validation for the final bundle.
"""

import argparse
import json
from pathlib import Path
from pprint import pformat
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F

from image2gps.data import GPSFrame, ImageGPSDataset, read_manifest, split_training
from scripts.cache_salad_features import load_salad
from scripts.export_salad_submission import native_backbone_state
from experiments.main_plus_v4.heading_lookup import UNIT, BINS, train_heading
from experiments.main_plus_v4.main_plus_v4_cv import train_salad_heads_fixed
from submission.export_submission import build_sources, import_file, upstream_definitions
from submission.verify_submission import reference_model

REPO = Path(__file__).resolve().parents[2]
FEATURES = REPO / "data/.combined-features"
FILES = ("model.py", "preprocess.py", "model.pt")


def sources(checkpoint, lookup):
    def read(path):
        return (REPO / path).read_text(encoding="utf-8")

    header = ("from __future__ import annotations\n\nfrom dataclasses import dataclass\n"
              "from types import SimpleNamespace\nimport math\n\nimport torch\nfrom torch import nn\n"
              "from torch.nn import functional as F\n")
    parts = (
        header,
        upstream_definitions(read("submission/torch_dino.py"), (
            "DinoEmbeddings", "DinoSelfAttention", "DinoAttention", "DinoLayerScale", "DinoMLP", "DinoBlock",
            "TorchDinov2")),
        upstream_definitions(read("image2gps/data.py"), ("EARTH_RADIUS_M", "wrap_longitude", "GPSFrame")),
        upstream_definitions(read("image2gps/model.py"), ("projection",)),
        upstream_definitions(read("submission/salad_adapter.py"), ("SALAD_CONFIG", "SaladAggregation")),
        upstream_definitions(read("scripts/run_salad_retrieval.py"), ("SaladHeads",)),
        f"GPS_FRAME = {pformat(checkpoint['gps_frame'])}\nLOOKUP = {pformat(lookup)}",
        read("experiments/main_plus_v4/salad_knn_adapter.py"),
    )
    _, preprocess = build_sources(checkpoint)
    return "\n\n\n".join(parts), preprocess


def pca(database, width, seed=5190):
    """Same projection as experiments.main_plus_v4.main_plus_v4.pca_similarity."""
    centre = database.mean(dim=0)
    torch.manual_seed(seed)
    _, _, basis = torch.pca_lowrank(database - centre, q=width, center=False)
    return centre, basis


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/baseline-repro/checkpoint.pt"),
                        help="supplies the GPS frame, zone grid and preprocessing (its DINOv2-S is not used)")
    parser.add_argument("--salad-weights", type=Path, default=Path("../third_party/dino_salad.ckpt"))
    parser.add_argument("--salad-source", type=Path, default=Path("../third_party/salad"))
    parser.add_argument("--dinov2-source", type=Path, default=Path("../third_party/dinov2"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed-session-holdout"))
    parser.add_argument("--database-splits", nargs="+", default=("training",), choices=("training", "validation"))
    parser.add_argument("--pca-width", type=int, default=512)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=0.01)
    parser.add_argument("--heading-bonus", type=float, default=0.03)
    parser.add_argument("--video-penalty", type=float, default=0.03)
    parser.add_argument("--retrieval-weight", type=float, default=0.9)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    torch.set_num_threads(8)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    regression = reference_model(checkpoint)
    frame = GPSFrame(**checkpoint["gps_frame"])
    train, validation = split_training(read_manifest(args.data_dir / "train.csv", require_heading=True), 0.2, 5, 5190)
    splits = {"training": train, "validation": validation}
    features = {}
    for split, samples in splits.items():
        f = torch.load(FEATURES / f"{split}.pt", map_location="cpu", weights_only=False)
        if f["images"] != [sample.name for sample in samples]:
            raise ValueError(f"Cached {split} features are not in manifest order")
        features[split] = f
    tr = features["training"]

    print("Training SALAD heads (20 epochs) and the heading network (60 epochs) on the training split", flush=True)
    heads = train_salad_heads_fixed(regression, frame, train, tr["salad_pooled"], tr["heading"])
    predict_heading, _ = train_heading(tr["salad_pooled"].float(), tr["heading"], "bins", 4, 60, ~tr["is_video_frame"])
    net, mean, std = predict_heading.state

    database = {key: torch.cat([features[s][key] for s in args.database_splits])
                for key in ("salad", "heading", "is_video_frame")}
    samples = [sample for s in args.database_splits for sample in splits[s]]
    positions = torch.tensor([frame.encode(sample.gps) for sample in samples], dtype=torch.float64)
    descriptors = F.normalize(database["salad"].float(), dim=1)
    centre, basis = pca(descriptors, args.pca_width)
    reduced = F.normalize((descriptors - centre) @ basis, dim=1)
    video = database["is_video_frame"]
    lookup = {
        "references": len(samples), "video_references": int(video.sum()) if args.video_penalty else 0,
        "pca_width": args.pca_width, "k": args.k, "temperature": args.temperature,
        "heading_bonus": args.heading_bonus, "retrieval_weight": args.retrieval_weight,
        "heading_bins": BINS, "zones": len(heads.zone_cells), "zone_width": heads.zone_width,
        "database_splits": list(args.database_splits),
    }
    backbone, aggregator = load_salad(args)
    state = {f"backbone.{k}": v.half() for k, v in native_backbone_state(backbone).items()}
    # Weights are stored in float16 and cast back to float32 when loaded (model.pt stays under 200 MB).
    def half(value):
        return value.half() if value.is_floating_point() else value

    state.update({f"aggregation.{k}": half(v) for k, v in aggregator.state_dict().items()})
    state.update({f"heads.{k}": half(v) for k, v in heads.state_dict().items()})
    state.update({f"heading.net.{k}": half(v) for k, v in net.state_dict().items()})
    state.update({"heading.mean": mean, "heading.std": std, "heading.bins": UNIT.clone(),
                  "pca_centre": centre, "pca_basis": basis.half(), "reference_descriptors": reduced.half(),
                  "reference_positions": positions, "reference_headings": database["heading"].float(),
                  "reference_offsets": -args.video_penalty * video.float()})
    model_source, preprocess_source = sources(checkpoint, lookup)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".salad-knn-", dir=args.output.parent) as directory:
        bundle = Path(directory) / "bundle"
        bundle.mkdir()
        (bundle / "model.py").write_text(model_source, encoding="utf-8")
        (bundle / "preprocess.py").write_text(preprocess_source, encoding="utf-8")
        torch.save(state, bundle / "model.pt")
        model = import_file(bundle / "model.py", "_salad_knn_model").get_model()
        result = model.load_state_dict(torch.load(bundle / "model.pt", map_location="cpu", weights_only=True),
                                       strict=True)
        assert not result.missing_keys and not result.unexpected_keys
        model.eval()

        # 1. The native encoder (float16-stored weights) agrees with the official ViT-B/14 + SALAD.
        pictures = torch.stack([ImageGPSDataset(validation[:4], frame)[i]["image"] for i in range(4)])
        with torch.inference_mode():
            tokens = backbone.forward_features(pictures)
            official = F.normalize(aggregator((
                tokens["x_norm_patchtokens"].reshape(-1, 16, 16, 768).permute(0, 3, 1, 2).contiguous(),
                tokens["x_norm_clstoken"])).half().float(), dim=1)
            native, _ = model.features(pictures)
        agreement = (native * official).sum(dim=1).min().item()
        print(f"Native float16-weight encoder vs official SALAD: min descriptor cosine {agreement:.6f}", flush=True)
        if agreement < 0.9999:
            raise ValueError("The native encoder disagrees with the official SALAD model")

        # 2. Cached-feature path through the bundle's own tables, and its agreement with the image path.
        val = features["validation"]
        with torch.inference_mode():
            descriptor = F.normalize(val["salad"].float(), dim=1)
            pooled = val["salad_pooled"].float()
            regressed = model.heads(pooled)["position"].double()
            cached = regressed.lerp(model.lookup(descriptor, model.heading(pooled)), args.retrieval_weight)
            from_images = model.predict_positions(pictures)
        truth = torch.tensor([frame.encode(sample.gps) for sample in validation], dtype=torch.float64)
        drift = ((from_images - cached[:4]).norm(dim=1) * frame.scale_m).max().item()
        print(f"Image path vs cached-feature path on 4 validation photos: max {drift:.4f} m", flush=True)
        if drift > 0.5:
            raise ValueError("Image and cached-feature predictions disagree")
        errors = ((cached - truth).norm(dim=1) * frame.scale_m)
        metrics = {"lookup": lookup, "native_encoder_min_cosine": agreement, "image_vs_cached_max_m": drift,
                   "model_pt_bytes": (bundle / "model.pt").stat().st_size}
        if "validation" not in args.database_splits:
            metrics["validation_cached"] = {"mean": errors.mean().item(), "median": errors.median().item()}
            print(f"Validation (cached features): mean {errors.mean():.2f} m, median {errors.median():.2f} m",
                  flush=True)
        print(f"model.pt: {metrics['model_pt_bytes'] / 2**20:.1f} MiB ({metrics['model_pt_bytes'] / 1e6:.1f} MB)",
              flush=True)
        (Path(directory) / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        output = Path(directory) / "out"
        output.mkdir()
        for name in FILES:
            (bundle / name).replace(output / name)
        (Path(directory) / "metrics.json").replace(output / "metrics.json")
        output.rename(args.output)
    print(f"Bundle written to {args.output}", flush=True)


if __name__ == "__main__":
    main()
