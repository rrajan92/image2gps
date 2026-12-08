"""Export a retrieval (+ optional regression blend) bundle for the CIS 5190 CPU evaluator.

Reuses export_submission.build_sources for the DINOv2 port, model heads, GPS frame and
preprocessing, and swaps in retrieval_adapter.py. The retrieval database is stored in
the same model.pt state dict as two fixed-shape buffers.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from pprint import pformat
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F

from image2gps.data import GPSFrame
from image2gps.model import Dinov2ImageGPSModel
from submission.export_submission import build_sources, import_file

HIDDEN = 384
SPANS = {"cls": (0, HIDDEN), "strips": (HIDDEN, 5 * HIDDEN), "gem": (5 * HIDDEN, 6 * HIDDEN)}


def descriptor(features, parts):
    pieces = [F.normalize(features[:, SPANS[p][0]:SPANS[p][1]].float(), dim=1) for p in parts]
    return F.normalize(torch.cat(pieces, dim=1), dim=1)


def regression_hidden_layer(checkpoint):
    """The trained regression model's 256-d hidden layer (`shared`), applied to cached features."""
    info = checkpoint["model_info"]
    model = Dinov2ImageGPSModel(
        config=info["backbone_config"], pooling=info["dino_pooling"],
        contiguous_pooling=info["contiguous_pooling"], zone_grid=info.get("zone_grid"),
        zone_refiner_widths=info.get("zone_refiner_widths", (128,)),
    )
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    return lambda features: model.shared(features[:, :HIDDEN]).detach()


def regression_heading(checkpoint):
    """The joint model's own heading head: cached features -> predicted (sin, cos), not normalized."""
    info = checkpoint["model_info"]
    model = Dinov2ImageGPSModel(
        config=info["backbone_config"], pooling=info["dino_pooling"],
        contiguous_pooling=info["contiguous_pooling"], zone_grid=info.get("zone_grid"),
        zone_refiner_widths=info.get("zone_refiner_widths", (128,)),
    )
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()

    def heading(features):
        with torch.no_grad():
            return model.predict_embeddings(features.float())["heading"]
    return heading


def dedicated_heading_state(feature_dir):
    """Train the separate heading predictor of scripts/heading_lookup.py (36 ten-degree bins, photos x4,
    60 epochs, seed 5190; settings chosen on an inner holdout of training photos) on the training split
    only, and return its tensors under the names retrieval_adapter.py expects."""
    from scripts.heading_lookup import UNIT, train_heading

    data = torch.load(feature_dir / "train.pt", weights_only=False)
    predict, _ = train_heading(data["features"].float(), data["heading"].float(), "bins", 4, 60, ~data["is_video_frame"])
    net, mean, std = predict.state
    state = {f"heading_net.{name}": tensor.detach().clone() for name, tensor in net.state_dict().items()}
    state.update(heading_mean=mean.clone(), heading_std=std.clone(), heading_bins=UNIT.clone())
    print(f"Dedicated heading predictor trained on {len(data['names'])} training images")
    return state


def geo_descriptor(features, parts, hidden_layer, geo_weight):
    """DINOv2 descriptor, optionally extended with the regression model's hidden layer (weight geo_weight)."""
    base = descriptor(features, parts)
    if not geo_weight:
        return base
    with torch.no_grad():
        hidden = F.normalize(hidden_layer(features.float()), dim=1)
    return F.normalize(torch.cat((base, geo_weight * hidden), dim=1), dim=1)


def database(feature_dir, splits, parts, gps_frame, photos_only, hidden_layer=None, geo_weight=0.0,
             video_penalty=0.0):
    descriptors, positions, offsets, headings = [], [], [], []
    for split in splits:
        data = torch.load(feature_dir / f"{split}.pt", weights_only=False)
        keep = ~data["is_video_frame"] if photos_only else torch.ones(len(data["names"]), dtype=torch.bool)
        descriptors.append(geo_descriptor(data["features"][keep], parts, hidden_layer, geo_weight))
        # Similarity offset: video frames must beat a photo by video_penalty to be preferred.
        offsets.append(-video_penalty * data["is_video_frame"][keep].float())
        # Recorded compass heading of each entry as (sin, cos), for the optional heading bonus.
        headings.append(data["heading"][keep].float())
        gps = data["gps"][keep].tolist()
        positions.append(torch.tensor([gps_frame.encode(tuple(g)) for g in gps]))
        print(f"Database: {len(gps)} images from {split}" + (" (photos only)" if photos_only else ""))
    headings = torch.cat(headings)
    if not torch.isfinite(headings).all():
        raise ValueError("Every database image needs a recorded heading")
    return (torch.cat(descriptors).float().contiguous(), torch.cat(positions).float().contiguous(),
            torch.cat(offsets).float().contiguous(), headings.contiguous())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="regression checkpoint (DINOv2 weights + heads)")
    parser.add_argument("--features", type=Path, default=Path("data/.retrieval-features"))
    parser.add_argument("--database-splits", nargs="+", default=("train",))
    parser.add_argument("--photos-only", action="store_true", help="leave video frames out of the database")
    parser.add_argument("--parts", nargs="+", default=("cls", "gem", "strips"))
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--temperature", type=float, required=True)
    parser.add_argument("--retrieval-weight", type=float, default=1.0, help="1 = pure retrieval")
    parser.add_argument("--video-penalty", type=float, default=0.0,
                        help="subtract this from the cosine similarity of video-frame album entries")
    parser.add_argument("--geo-weight", type=float, default=0.0,
                        help="append the regression hidden layer to the descriptor with this weight (0 = off)")
    parser.add_argument("--heading-bonus", type=float, default=0.0,
                        help="add this x (predicted heading . entry heading) to the similarity (0 = off)")
    parser.add_argument("--heading-source", choices=("dedicated", "joint"), default="dedicated",
                        help="dedicated: a separate heading MLP trained here on the training split "
                             "(scripts/heading_lookup.py settings); joint: the checkpoint's own heading head")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint["model_info"]["backbone"] != "dinov2-small":
        raise ValueError("Retrieval export expects the DINOv2-small checkpoint")
    gps_frame = GPSFrame(**checkpoint["gps_frame"])
    hidden_layer = regression_hidden_layer(checkpoint) if args.geo_weight else None
    descriptors, positions, offsets, headings = database(
        args.features, args.database_splits, args.parts, gps_frame, args.photos_only, hidden_layer, args.geo_weight,
        args.video_penalty)
    config = {
        "parts": tuple(args.parts), "k": args.k, "temperature": args.temperature,
        "retrieval_weight": args.retrieval_weight, "photos_only": args.photos_only,
        "database_splits": tuple(args.database_splits), "geo_weight": args.geo_weight,
        "video_penalty": args.video_penalty, "video_count": int((offsets != 0).sum()),
        "heading_bonus": args.heading_bonus,
        "heading_source": args.heading_source if args.heading_bonus else None,
        "database_size": len(descriptors), "descriptor_width": descriptors.shape[1],
    }
    heading_state = {}
    if args.heading_bonus and args.heading_source == "dedicated":
        heading_state = dedicated_heading_state(args.features)
        config["heading_bins"] = len(heading_state["heading_bins"])
    model_source, preprocess_source = build_sources(
        checkpoint, adapter="retrieval_adapter.py", extra_constants=f"\nRETRIEVAL = {pformat(config)}",
    )
    state = dict(checkpoint["model"])
    state["retrieval_descriptors"] = descriptors
    state["retrieval_positions"] = positions
    if args.video_penalty:
        state["retrieval_offsets"] = offsets
    if args.heading_bonus:
        state["retrieval_headings"] = headings
    state.update(heading_state)

    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        work = Path(directory) / "bundle"
        work.mkdir()
        (work / "model.py").write_text(model_source, encoding="utf-8")
        (work / "preprocess.py").write_text(preprocess_source, encoding="utf-8")
        module = import_file(work / "model.py", "_export_retrieval_model")
        preprocess = import_file(work / "preprocess.py", "_export_retrieval_preprocess")
        if tuple(preprocess.ImageTransform(augment=False).size) != (224, 224):
            raise ValueError("The course requires 224 x 224 images.")
        result = module.Model().load_state_dict(state, strict=True)
        assert not result.missing_keys and not result.unexpected_keys
        torch.save(state, work / "model.pt")
        work.rename(output)
    size_mb = (output / "model.pt").stat().st_size / 1e6
    print(f"Exported {config} -> {output} (model.pt {size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
