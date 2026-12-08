"""Ablate SALAD shortlist width, heading, and retrieval confidence on cached features."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from image2gps.data import GPSFrame, distance_m, read_manifest, split_training
from image2gps.retrieval import candidate_spread_m, descriptor, heading_scores, patch_reference_ids, weighted_position
from image2gps.train import write_predictions
from scripts.multiview_patch_scores import multiview_patch_scores
from scripts.run_dinov2_partial_finetune import encode_predictions
from scripts.run_heading_retrieval import error_summary, group_training_views
from scripts.run_retrieval_positions import read_predictions
from scripts.run_salad_retrieval import AnchorBank, SaladHeads, groups_for, load_salad_features
from scripts.run_zone_query_ablation import save_csv
from submission.verify_submission import reference_model


@dataclass
class Estimates:
    variants: dict
    gates: dict
    diagnostics: dict


def consensus_position(scores, locations, temperature):
    """Limit averaging across disconnected modes in the anchor distribution."""
    _, weights = weighted_position(scores, locations, temperature)
    nearby = torch.cdist(locations, locations) <= 20
    peak = (nearby * weights[:, None]).sum(dim=2).argmax(dim=1)
    group = nearby[torch.arange(len(peak)), peak]
    return weighted_position(scores.masked_fill(~group, -torch.inf), locations, temperature)[0]


def compare(args, split, samples, model, frame, banks, config, head, salad_paths, gallery):
    dino = torch.load(args.incumbent_feature_dir / f"{split}.pt", map_location="cpu", weights_only=True)
    salad = load_salad_features(salad_paths[split], samples)
    h = model.hidden_size
    old = read_predictions(args.incumbent_run / f"{split}_predictions.csv", samples)
    saved = read_predictions(args.challenger_run / f"{split}_predictions.csv", samples)
    gate = torch.tensor([float(row["retrieval_weight"]) for row in old], dtype=torch.float64)
    truth = torch.tensor([frame.encode(sample.gps) for sample in samples], dtype=torch.float64)
    outputs, salad_outputs = model.predict_embeddings(dino[:, :6 * h]), head(salad["pooled"])
    baseline = outputs["position"].double()
    dino_bank, salad_bank = banks
    training_points, training_bins = gallery
    dq, sq = descriptor(dino, h), F.normalize(salad["descriptor"].float(), dim=1)
    ds, _ = dino_bank.similarities(dq)
    ss, visual = salad_bank.similarities(sq)
    ids = visual.topk(10, dim=1).indices
    locations = salad_bank.bank[1][ids]
    temperature = config["temperature"]

    def rerank(bank, query, patch, heading, similarities, heading_weight):
        return bank.rerank(query, patch, heading, similarities, ids, {**config, "heading_weight": heading_weight})

    def retrieve(scores, count=5, *, points=locations, temp=temperature):
        return weighted_position(scores[:, :count], points[:, :count], temp)

    dw, sw = outputs["heading"], salad_outputs["heading"]
    patch = dino[:, 6 * h:]
    s_patch = salad["patches"]
    dino_scores = rerank(dino_bank, dq, patch, dw, ds, config["heading_weight"])
    salad_scores = rerank(salad_bank, sq, s_patch, sw, ss, config["heading_weight"])
    scores = (dino_scores + salad_scores) / 2
    center, weights = retrieve(scores)
    def fixed(estimates):
        return baseline.lerp(estimates, gate[:, None])

    salad_center = retrieve(salad_scores)[0]
    variants = {
        "incumbent-26.6": encode_predictions(old, frame),
        "submitted-salad-architecture": fixed(center),
        "gps-head-only": baseline,
        "salad-head-only": salad_outputs["position"].double(),
        "dual-retrieval-only": center,
        "salad-retrieval-only": salad_center,
        "dual-top3": fixed(retrieve(scores, 3)[0]),
        "dual-top10": fixed(retrieve(scores, 10)[0]),
        "dual-sharper": fixed(retrieve(scores, temp=temperature / 2)[0]),
        "dual-smoother": fixed(retrieve(scores, temp=temperature * 2)[0]),
        "dual-local-consensus": fixed(consensus_position(scores[:, :5], locations[:, :5] * frame.scale_m, temperature) / frame.scale_m),
        "salad-shortlist-dino-rerank": fixed(retrieve(dino_scores)[0]),
        "salad-shortlist-salad-rerank": fixed(salad_center),
        "dual-salad-heavy": fixed(retrieve(0.25 * dino_scores + 0.75 * salad_scores)[0]),
    }
    for strength in (0.0, 0.15):
        d = rerank(dino_bank, dq, patch, dw, ds, strength)
        s = rerank(salad_bank, sq, s_patch, sw, ss, strength)
        variants[f"dual-heading-{strength:g}"] = fixed(retrieve((d + s) / 2)[0])
        variants[f"salad-pure-heading-{strength:g}"] = retrieve(s)[0]

    # Keep anchor scores fixed and substitute a weighted GPS estimate from individual references.
    orientation = F.normalize(sw, dim=1)
    image_similarity = sq @ salad_bank.vectors.T
    heading_agreement = orientation @ salad_bank.headings.T
    salad_views = image_similarity + config["heading_weight"] * heading_agreement
    eligible = ids[:, :5, None] == salad_bank.image_ids[None, None, :]
    scores_within, refs = salad_views[:, None].masked_fill(~eligible, -torch.inf).topk(3, dim=2)
    within = ((scores_within / temperature).softmax(dim=2)[..., None] * training_points[refs]).sum(dim=2)
    variants["dual-salad-training-coordinates"] = fixed((within * weights[..., None]).sum(dim=1))
    variants.update({
        "salad-pure-top3": retrieve(salad_scores, 3)[0],
        "salad-pure-top10": retrieve(salad_scores, 10)[0],
        "salad-pure-sharper": retrieve(salad_scores, temp=temperature / 2)[0],
        "salad-pure-smoother": retrieve(salad_scores, temp=temperature * 2)[0],
        "salad-pure-training-coordinates": retrieve(salad_scores, points=within)[0],
        "salad-pure-local-consensus": consensus_position(
            salad_scores[:, :5], locations[:, :5] * frame.scale_m, temperature,
        ) / frame.scale_m,
        "salad-pure-visual-only": retrieve(visual.gather(1, ids))[0],
    })
    short_ids = ids[:, :5]
    directional = heading_scores(ss, orientation, salad_bank.bank, short_ids, config["heading_weight"])
    variants["salad-pure-global-and-yaw"] = retrieve(directional)[0]
    first_reference = patch_reference_ids(
        sq, orientation, short_ids, salad_bank.image_ids, salad_bank.vectors,
        salad_bank.headings, config["heading_weight"],
    )
    multi = multiview_patch_scores(
        F.normalize(s_patch.float(), dim=-1), salad_bank.patches, image_similarity, heading_agreement,
        short_ids, salad_bank.image_ids, training_bins, first_reference,
        config["heading_weight"], config["patch_weight"],
    )
    for name in ("2-views-yaw", "3-views-yaw", "3-views-patch"):
        variants[f"salad-pure-{name}"] = retrieve(directional + multi[name])[0]

    # Compare the same reranked position under different confidence estimates.
    salad_visual = visual.gather(1, ids[:, :5])
    visual_center, visual_weights = weighted_position(salad_visual, locations[:, :5], temperature)
    visual_spread = candidate_spread_m(locations[:, :5], visual_center, visual_weights, frame.scale_m)
    dual_spread = candidate_spread_m(locations[:, :5], center, weights, frame.scale_m)
    disagreement = (retrieve(dino_scores)[0] - salad_center).norm(dim=1) * frame.scale_m
    gates = {"incumbent": gate, "retrieval-only": torch.ones_like(gate)}
    for radius in (30, 60, 120, 240):
        for kind, spread in (("salad-shortlist", visual_spread), ("dual-reranked", dual_spread),
                             ("dual-agreement", torch.maximum(dual_spread, disagreement))):
            gates[f"{kind}-{radius}m"] = (1 - spread / radius).clamp(0, 1)
    salad_weight = (1 - visual_spread / 120).clamp(0, 1)[:, None]
    variants["salad-only-120m-gate"] = salad_outputs["position"].double().lerp(salad_center, salad_weight)

    difference = (variants["submitted-salad-architecture"] - encode_predictions(saved, frame)).norm(dim=1) * frame.scale_m
    if difference.mean() > 0.025:
        raise ValueError(f"Cached reproduction differed from verified CPU {split} output")
    candidate_errors = (locations[:, :5] - truth[:, None]).norm(dim=2) * frame.scale_m
    top = scores[:, :5].argmax(dim=1)
    diagnostics = {
        "mean_incumbent_gate": gate.mean().item(),
        "anchor_oracle_m": error_summary(candidate_errors.amin(dim=1).tolist()),
        "top_reranked_anchor_m": error_summary(candidate_errors.gather(1, top[:, None]).flatten().tolist()),
        "oracle_pick_baseline_or_retrieval_m": error_summary(
            ((baseline - truth).norm(dim=1).minimum((center - truth).norm(dim=1)) * frame.scale_m).tolist(),
        ),
        "validated_bundle_mean_delta_m": difference.mean().item(),
    }
    return Estimates(variants, {name: baseline.lerp(center, weight[:, None]) for name, weight in gates.items()}, diagnostics)


def calibrate(validation, samples, frame):
    sessions = defaultdict(list)
    for i, sample in enumerate(samples):
        sessions[sample.recording.partition("/")[0]].append(i)
    if len(sessions) < 2:
        raise ValueError("Gate selection requires at least two separate validation sessions")
    truth = torch.tensor([frame.encode(s.gps) for s in samples], dtype=torch.float64)
    errors = {name: (position - truth).norm(dim=1) * frame.scale_m for name, position in validation.gates.items()}

    def select(indices):
        return min(errors, key=lambda name: errors[name][indices].mean().item())

    result = torch.empty_like(truth)
    audit = {}
    for session, indices in sessions.items():
        calibrate_on = [i for name, group in sessions.items() if name != session for i in group]
        name = select(calibrate_on)
        result[indices] = validation.gates[name][indices]
        audit[session] = {"gate": name, "fit_count": len(calibrate_on), "evaluation_count": len(indices)}
    final = select(list(range(len(samples))))
    return result, final, audit


def record(args, split, samples, variants, frame):
    incumbent = read_predictions(args.incumbent_run / f"{split}_predictions.csv", samples)
    groups = groups_for(samples, incumbent, split)
    summary = []
    for variant, locations in variants.items():
        folder = args.output / variant
        folder.mkdir(parents=True, exist_ok=True)
        rows = []
        for sample, point in zip(samples, locations.tolist()):
            gps = frame.decode(point)
            rows.append({"image": sample.name, "predicted_latitude": gps[0], "predicted_longitude": gps[1],
                         "latitude": sample.gps[0], "longitude": sample.gps[1], "error_m": distance_m(gps, sample.gps)})
        write_predictions(folder / f"{split}_predictions.csv", rows)
        for group, indices in groups.items():
            summary.append({"split": split, "variant": variant, "group": group,
                            **error_summary([rows[i]["error_m"] for i in indices])})
    return summary


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("incumbent-run", "challenger-run", "incumbent-feature-dir", "salad-run", "salad-head", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed-session-holdout"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    torch.set_num_threads(4)
    incumbent = json.loads((args.incumbent_run / "metrics.json").read_text())
    config = incumbent["deployment_gate"]
    checkpoint = torch.load(incumbent["source_checkpoint"], map_location="cpu", weights_only=True)
    frame = GPSFrame(**checkpoint["gps_frame"])
    model = reference_model(checkpoint)
    train, validation = split_training(read_manifest(args.data_dir / "train.csv", require_heading=True), 0.2, 5, 5190)
    if [sample.name for sample in validation] != checkpoint["validation_images"]:
        raise ValueError("Validation split differs from the incumbent checkpoint")
    test = read_manifest(args.data_dir / "test.csv", require_heading=False)
    salad_paths = json.loads((args.salad_run / "features.json").read_text())["splits"]
    saved_head = torch.load(args.salad_head, map_location="cpu", weights_only=True)
    if Path(saved_head["feature_source"]).resolve() != args.salad_run.resolve():
        raise ValueError("The SALAD head was trained with a different feature cache")
    head = SaladHeads(model.zone_cells, model.zone_width).eval()
    head.load_state_dict(saved_head["head"])
    salad = load_salad_features(salad_paths["training"], train)
    dino = torch.load(args.incumbent_feature_dir / "training.pt", map_location="cpu", weights_only=True)
    headings = torch.tensor([sample.heading for sample in train])
    h = model.hidden_size
    banks = (AnchorBank(train, frame, descriptor(dino, h), dino[:, 6 * h:], headings),
             AnchorBank(train, frame, F.normalize(salad["descriptor"].float(), dim=1), salad["patches"], headings))
    training_points, _, groups = group_training_views(train, frame, 10, 8)
    training_bins = torch.empty(len(train), dtype=torch.long)
    for (_, heading_bin), indices in groups.items():
        training_bins[indices] = heading_bin
    gallery = training_points, training_bins
    print(f"Using cached features from {len(train)} training images; evaluating {len(validation)} validation images", flush=True)
    del salad, dino
    val = compare(args, "validation", validation, model, frame, banks, config, head, salad_paths, gallery)
    calibrated, gate, audit = calibrate(val, validation, frame)
    print(f"Gate choices by validation session: {audit}", flush=True)
    local = compare(args, "test", test, model, frame, banks, config, head, salad_paths, gallery)
    val.variants["cross-session-gate"] = calibrated
    local.variants["cross-session-gate"] = local.gates[gate]
    args.output.mkdir(parents=True)
    summary = []
    for split, samples, result in (("validation", validation, val), ("test", test, local)):
        variants = {**result.variants, **{f"gate-{name}": positions for name, positions in result.gates.items()
                                         if name not in {"incumbent", "retrieval-only"}}}
        summary.extend(record(args, split, samples, variants, frame))
    save_csv(args.output / "summary.csv", summary)
    diagnostics = {"validation": val.diagnostics, "test": local.diagnostics,
                   "gate_selection": {"validation": audit, "local_test": gate}}
    (args.output / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2) + "\n")
    for row in sorted((row for row in summary if row["group"] == "all"), key=lambda row: (row["split"], row["mean"])):
        print(row["split"], row["variant"], " / ".join(f"{row[key]:.2f}" for key in ("mean", "p50", "p90")))


if __name__ == "__main__":
    main()
