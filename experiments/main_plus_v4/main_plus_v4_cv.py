"""Leave-one-round-out CV of main's SALAD dual reranker and the v4-based changes (experiments/main_plus_v4/main_plus_v4.py).

Reuses the 5 photo-round folds of experiments/main_plus_v4/cv_rounds.py and their cached fold models (runs/cv-rounds/folds):
each fold's regression model, its own heading head and v4's dedicated DINO heading predictor were trained
without the held-out round. Per fold this script also trains, on the fold's database only,
  * main's SALAD heads (fixed 20 epochs, since the held-out round may not pick an epoch),
  * the dedicated SALAD heading predictor (36 bins, photos x4, 60 epochs).
Main's gate keeps the radius / weight cap fitted on the fixed validation split.

Regime K: the database is every other round plus all video. Regime N: also drops every photo taken at the
held-out round's points (the other route's photos stay ~10 m away).
"""

import argparse
from argparse import Namespace
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from image2gps.location_batches import InterleavedLocationBatchSampler
from image2gps.retrieval import descriptor
from image2gps.zones import zone_loss, zone_targets
from experiments.main_plus_v4.cv_rounds import ROUNDS, SHORT, attempt_of
from experiments.main_plus_v4.heading_lookup import train_heading
from experiments.main_plus_v4.main_plus_v4 import FEATURES, HIDDEN, Setup, bootstrap, errors_m, photo_first_bank
from scripts.run_salad_retrieval import AnchorBank, SaladHeads

FOLDS = Path("runs/cv-rounds/folds")


def train_salad_heads_fixed(model, frame, samples, pooled, headings, seed=5190, epochs=20):
    """run_salad_retrieval.train_heads with the final epoch kept (no held-out selection)."""
    torch.manual_seed(seed)
    head = SaladHeads(model.zone_cells, model.zone_width)
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.001)
    sampler = InterleavedLocationBatchSampler(samples, frame, 20, 64, seed, balance_exponent=0.5)
    positions = torch.tensor([frame.encode(sample.gps) for sample in samples])
    zone_ids, covered = zone_targets(positions, head.zone_cells, head.zone_width)
    for _ in range(epochs):
        head.train()
        for indices in sampler:
            prediction = head(pooled[indices])
            loss = zone_loss(head, prediction, positions[indices], zone_ids[indices], covered[indices], 0.25,
                             training=True)
            loss = loss + 0.05 * F.mse_loss(prediction["heading"], headings[indices])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 5, error_if_nonfinite=True)
            optimizer.step()
    return head.eval()


def subset(f, idx):
    idx = torch.as_tensor(idx)
    out = {}
    for key, value in f.items():
        if isinstance(value, torch.Tensor):
            out[key] = value[idx]
        elif isinstance(value, list):
            out[key] = [value[i] for i in idx.tolist()]
    return out


def fold_setup(base, everything, samples, round_name, regime, cache):
    """A Setup whose 'training' is the fold database and 'validation' the held-out round."""
    fold = torch.load(FOLDS / f"{round_name}_{regime}.pt", weights_only=False)
    heads = torch.load(FOLDS / f"{round_name}_{regime}_heading.pt", weights_only=False)
    d, q = np.asarray(fold["train_idx"]), np.asarray(fold["query_idx"])
    s = Setup.__new__(Setup)
    s.frame, s.model = base.frame, base.model
    db, query = subset(everything, d), subset(everything, q)
    db["shared"], query["shared"] = fold["hidden"][d], fold["hidden"][q]
    query["regression"] = torch.tensor([s.frame.encode(tuple(p)) for p in fold["reg"]], dtype=torch.float64)
    query["model_heading"] = heads["joint"].float()
    query["dedicated DINO"] = heads["dedicated"].float()
    db_samples = [samples[i] for i in d]
    s.samples = {"training": db_samples}
    key = f"{round_name}_{regime}"
    if key not in cache:
        photos = ~db["is_video_frame"]
        head = train_salad_heads_fixed(base.model, base.frame, db_samples, db["salad_pooled"], db["heading"])
        predict, _ = train_heading(db["salad_pooled"].float(), db["heading"], "bins", 4, 60, photos)
        with torch.no_grad():
            out = head(query["salad_pooled"])
            cache[key] = {"salad_heading": out["heading"], "salad_position": out["position"].double(),
                          "dedicated SALAD": predict(query["salad_pooled"].float())}
    query.update(cache[key])
    s.f = {"training": db, "validation": query}
    s.dino_bank = AnchorBank(db_samples, s.frame, descriptor(db["dino"], HIDDEN), db["dino"][:, 6 * HIDDEN:],
                             db["heading"])
    s.salad_bank = AnchorBank(db_samples, s.frame, F.normalize(db["salad"].float(), dim=1), db["salad_patches"],
                              db["heading"])
    s.locations = s.dino_bank.bank[1]
    s.val_attempts = np.array([attempt_of(samples[i].name) for i in q])
    return s


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/main-plus-v4"))
    parser.add_argument("--regimes", nargs="+", default=("K", "N"))
    args = parser.parse_args()
    from experiments.main_plus_v4.main_plus_v4 import candidate_variants
    base = Setup(Path("runs/baseline-repro/checkpoint.pt"), Path("data/processed-session-holdout"), args.output,
                 args.output / "salad-gps-heads.pt")
    gate_fit = json.loads((args.output / "gate_fit.json").read_text())
    samples = base.samples["training"] + base.samples["validation"]
    everything = {}
    for key in ("dino", "salad", "salad_pooled", "salad_patches", "xy", "heading", "is_video_frame", "images"):
        a, b = base.f["training"][key], base.f["validation"][key]
        everything[key] = a + b if isinstance(a, list) else torch.cat((a, b))
    cache_path = args.output / "cv_heading_cache.pt"
    cache = torch.load(cache_path, weights_only=False) if cache_path.is_file() else {}
    results = {}
    for regime in args.regimes:
        per_variant, attempts = {}, []
        for round_name in ROUNDS:
            s = fold_setup(base, everything, samples, round_name, regime, cache)
            torch.save(cache, cache_path)
            truth = s.f["validation"]["xy"]
            variants = candidate_variants(s, gate_fit["radius_m"], gate_fit["max_weight"])
            line = []
            for name, positions in variants.items():
                err = errors_m(positions, truth, s.frame)
                per_variant.setdefault(name, []).append(err)
                line.append(f"{err.mean():6.2f}")
            attempts.append(s.val_attempts)
            print(f"[{regime}] {SHORT[round_name]:28s} n={len(truth):3d} " + " ".join(line), flush=True)
        attempts = np.concatenate(attempts)
        reference = np.concatenate(per_variant["main as shipped"])
        print(f"\n[{regime}] pooled over {len(reference)} photos (mean / median / P90; change vs main as shipped,"
              f" 95% CI over attempts)")
        rows = []
        for name, errs in per_variant.items():
            err = np.concatenate(errs)
            lo, hi = bootstrap(err - reference, attempts)
            per_round = [float(e.mean()) for e in errs]
            rows.append({"variant": name, "mean": float(err.mean()), "median": float(np.median(err)),
                         "p90": float(np.percentile(err, 90)), "delta": float((err - reference).mean()),
                         "ci": [float(lo), float(hi)], "per_round": per_round,
                         "rounds_better": int(sum(a < b for a, b in zip(per_round,
                                                                        [e.mean() for e in per_variant["main as shipped"]])))})
            print(f"  {name:62s} {err.mean():6.2f} {np.median(err):6.2f} {np.percentile(err, 90):6.2f}  "
                  f"{rows[-1]['delta']:+6.2f} [{lo:+.2f}, {hi:+.2f}]  better on {rows[-1]['rounds_better']}/5 rounds")
        results[regime] = rows
    (args.output / "cv_summary.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
