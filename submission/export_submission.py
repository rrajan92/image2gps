"""Export a self-contained three-file bundle for the CIS 5190 CPU evaluator."""

from __future__ import annotations

import argparse
import ast
import importlib.util
from pathlib import Path
from pprint import pformat
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch


HERE = Path(__file__).resolve().parent
REPO = HERE.parent

# The only substitution in the copied upstream model source. The course
# lists PyTorch/torchvision, but not the Transformers dependency.
TRANSFORMERS_INIT = '''        try:
            from transformers import Dinov2Config, Dinov2Model
        except ImportError as error:
            raise ValueError("DINOv2 requires Transformers. Install requirements-dino.txt.") from error

        if config is None:
            self.backbone = Dinov2Model.from_pretrained("facebook/dinov2-small", use_safetensors=True)
        else:
            self.backbone = Dinov2Model(Dinov2Config.from_dict(config))'''


def upstream_definitions(source, names):
    """Copy selected declarations verbatim, including their decorators."""
    tree = ast.parse(source)
    declarations = {}
    lines = source.splitlines(keepends=True)
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            declarations[node.name] = "".join(lines[start - 1:node.end_lineno])
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    declarations[target.id] = "".join(lines[node.lineno - 1:node.end_lineno])
    return "\n\n".join(declarations[name] for name in names)


def import_file(path, module_name):
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def build_sources(checkpoint):
    info = checkpoint["model_info"]
    backbone = info["backbone"]
    retrieval_kwargs = checkpoint.get("retrieval")
    patch_features = bool(retrieval_kwargs and retrieval_kwargs.get("patch_weight"))
    upstream_model = (REPO / "image2gps/model.py").read_text(encoding="utf-8")
    upstream_data = (REPO / "image2gps/data.py").read_text(encoding="utf-8")
    if backbone == "dinov2-small":
        spatial_attention = info.get("spatial_attention", "none")
        definitions = ("projection", "DINO_POOLING", "DINO_GPS_CORRECTIONS", "Dinov2ImageGPSModel")
        if spatial_attention != "none" or patch_features:
            definitions += ("SpatialDinov2ImageGPSModel",)
        if patch_features:
            definitions += ("PatchFeatureDinov2ImageGPSModel",)
        core = upstream_definitions(
            upstream_model, definitions,
        )
        if core.count(TRANSFORMERS_INIT) != 1:
            raise ValueError("The upstream DINOv2 constructor changed. Review the adapter.")
        core = core.replace(TRANSFORMERS_INIT, "        self.backbone = TorchDinov2(config)")
        native = (HERE / "torch_dino.py").read_text(encoding="utf-8")
        base_class = "Dinov2ImageGPSModel"
        kwargs = {
            "config": info["backbone_config"],
            "pooling": info.get("dino_pooling", "quadrants"),
            "contiguous_pooling": info.get("contiguous_pooling", False),
            "shared_residual": info.get("shared_residual", False),
            "gps_correction": info.get("gps_correction", "none"),
            "zone_grid": info.get("zone_grid"),
            "zone_refiner_widths": info.get("zone_refiner_widths", (128,)),
            "heading_gem": info.get("heading_gem", False),
        }
        if patch_features:
            base_class = "PatchFeatureDinov2ImageGPSModel"
        elif spatial_attention != "none":
            base_class = "SpatialDinov2ImageGPSModel"
            kwargs["spatial_attention"] = spatial_attention
    elif backbone == "resnet18":
        core = upstream_definitions(upstream_model, ("projection", "ImageGPSModel"))
        native = ""
        base_class = "ImageGPSModel"
        kwargs = {"pretrained": False}
    else:
        raise ValueError(f"Unsupported backbone {backbone!r}; review the adapter.")

    retrieval = ""
    if retrieval_kwargs is not None:
        if backbone != "dinov2-small":
            raise ValueError("The retrieval adapter requires DINOv2")
        source = (REPO / "image2gps/retrieval.py").read_text(encoding="utf-8")
        retrieval = upstream_definitions(source, (
            "descriptor", "best_view_per_anchor", "visual_candidates", "heading_scores", "weighted_position",
            "candidate_spread_m", "visual_confidence", "blend_positions", "patch_similarity",
            "patch_reference_ids", "HeadingRetrieval",
        ))

    # The full GPSFrame definition preserves the training origin, radius and
    # conversion verbatim. Its Sample annotation is deferred in this module.
    gps = upstream_definitions(upstream_data, ("EARTH_RADIUS_M", "wrap_longitude", "GPSFrame"))
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=REPO, text=True
    ).strip()
    header = (
        f"# Generated from image2gps commit {revision}.\n"
        "# Regenerate from the matching training checkout; do not edit generated code.\n"
        "from __future__ import annotations\n"
    )
    model = header + """
import math
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18, ResNet18_Weights

""" + "\n\n".join((
        native, core, gps, retrieval,
        f"SubmissionBackbone = {base_class}\nMODEL_KWARGS = {pformat(kwargs)}\n"
        f"GPS_FRAME = {pformat(checkpoint['gps_frame'])}\nRETRIEVAL_KWARGS = {pformat(retrieval_kwargs)}",
        (HERE / "model_adapter.py").read_text(encoding="utf-8"),
    ))
    preprocess = header + """
import csv
from pathlib import Path
from PIL import Image, ImageOps
import torch
from torchvision import transforms
from torchvision.models import ResNet18_Weights

""" + upstream_definitions(upstream_data, ("ImageTransform",)) + "\n\n" + (
        HERE / "preprocess_adapter.py"
    ).read_text(encoding="utf-8")
    return model, preprocess


def export(checkpoint_path, output):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model, preprocess = build_sources(checkpoint)
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    # Validate before publishing a complete bundle. A mismatched model,
    # checkpoint, or source revision must never silently load partial weights.
    with TemporaryDirectory(dir=output.parent) as directory:
        work = Path(directory) / "bundle"
        work.mkdir()
        (work / "model.py").write_text(model, encoding="utf-8")
        (work / "preprocess.py").write_text(preprocess, encoding="utf-8")
        model_module = import_file(work / "model.py", "_export_model")
        preprocess_module = import_file(work / "preprocess.py", "_export_preprocess")
        if tuple(preprocess_module.ImageTransform(augment=False).size) != (224, 224):
            raise ValueError("The course requires 224 x 224 images.")
        instance = model_module.Model()
        result = instance.load_state_dict(checkpoint["model"], strict=True)
        assert not result.missing_keys and not result.unexpected_keys
        torch.save(checkpoint["model"], work / "model.pt")
        print(f"Exported {len(instance.state_dict())} matching tensors.")
        work.rename(output)
    print(f"Submission files: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.checkpoint, args.output)


if __name__ == "__main__":
    main()
