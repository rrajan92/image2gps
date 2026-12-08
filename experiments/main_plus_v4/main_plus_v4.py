"""Reproduce main's SALAD dual reranker offline, then add the v4 lookup ideas on top of it.

Everything runs on cached features (experiments/main_plus_v4/cache_combined_features.py), so each variant takes seconds.
Main's pipeline is rebuilt from main's own functions (image2gps.retrieval, run_salad_retrieval.AnchorBank,
train_heads), with its default deployment settings: 5 candidates, temperature 0.035, heading weight 0.05,
patch weight 1.6, and the radius / weight-cap gate fitted by run_retrieval_gate.calibrate.

The regression model is the CPU stand-in of the same config (runs/baseline-repro, sqrt cell balancing).
"""

import argparse
from argparse import Namespace
import copy
import csv
import json
import math
from pathlib import Path
import re

import numpy as np
import torch
from torch.nn import functional as F

from image2gps.data import GPSFrame, read_manifest, split_training
from image2gps.retrieval import (
    candidate_spread_m, descriptor, heading_scores, visual_candidates, visual_confidence, weighted_position,
)
from experiments.main_plus_v4.heading_lookup import train_heading
from scripts.run_heading_retrieval import group_training_views
from scripts.run_salad_retrieval import AnchorBank, SaladHeads, train_heads
from submission.verify_submission import reference_model

FEATURES = Path("data/.combined-features")
HIDDEN = 384
MAIN = {"candidates": 5, "temperature": 0.035, "heading_weight": 0.05, "patch_weight": 1.6}
RADII, CAPS = (20, 40, 60, 100, 160), (0, 0.25, 0.5, 0.75, 1)


def errors_m(positions, truth, frame):
    """Haversine-equivalent error in metres (local tangent plane of the GPS frame, float64)."""
    return ((positions.double() - truth.double()).norm(dim=1) * frame.scale_m).numpy()


class Setup:
    def __init__(self, checkpoint, data_dir, output, salad_head=None, seed=5190):
        torch.set_num_threads(8)
        ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model = reference_model(ck).eval()
        self.frame = GPSFrame(**ck["gps_frame"])
        train, val = split_training(read_manifest(data_dir / "train.csv", require_heading=True), 0.2, 5, seed)
        test = read_manifest(data_dir / "test.csv", require_heading=False)
        self.samples = {"training": train, "validation": val, "test": test}
        self.f = {}
        for split, samples in self.samples.items():
            f = torch.load(FEATURES / f"{split}.pt", map_location="cpu", weights_only=False)
            if f["images"] != [s.name for s in samples]:
                raise ValueError(f"Feature order differs from the manifest for {split}")
            f["xy"] = torch.tensor([self.frame.encode(s.gps) for s in samples], dtype=torch.float64)
            with torch.no_grad():
                out = self.model.predict_embeddings(f["dino"][:, :6 * HIDDEN])
                f["regression"] = out["position"].double()
                f["model_heading"] = out["heading"]
                f["shared"] = self.model.shared(f["dino"][:, :HIDDEN])
            self.f[split] = f
        tr = self.f["training"]
        self.labels = tr["heading"]
        self.dino_bank = AnchorBank(train, self.frame, descriptor(tr["dino"], HIDDEN), tr["dino"][:, 6 * HIDDEN:],
                                    self.labels)
        self.salad_bank = AnchorBank(train, self.frame, F.normalize(tr["salad"].float(), dim=1), tr["salad_patches"],
                                     self.labels)
        assert torch.equal(self.dino_bank.bank[1], self.salad_bank.bank[1])
        self.locations = self.dino_bank.bank[1]
        output.mkdir(parents=True, exist_ok=True)
        if salad_head is None or not Path(salad_head).is_file():
            args = Namespace(seed=seed, epochs=20, output=output, salad_run=FEATURES)
            head = train_heads(args, self.model, self.frame, train, val, tr["salad_pooled"],
                               self.f["validation"]["salad_pooled"], self.labels)
        else:
            head = SaladHeads(self.model.zone_cells, self.model.zone_width)
            head.load_state_dict(torch.load(salad_head, map_location="cpu", weights_only=True)["head"])
        self.salad_head = head.eval()
        with torch.no_grad():
            for f in self.f.values():
                f["salad_heading"] = self.salad_head(f["salad_pooled"])["heading"]
        sessions = [s.recording.partition("/")[0] for s in val]
        self.val_sessions = np.array(sessions)
        self.val_attempts = np.array([re.sub(r"/[^/]+$", "", s.name) for s in val])

    # ---- main's pipeline -------------------------------------------------------------------------
    def gate_inputs(self, split, cfg=MAIN):
        """Heading-reranked prototype retrieval on the DINO bank: confidence and spread for the gate."""
        f = self.f[split]
        similarity, visual, ids, locs = visual_candidates(f["dino"], HIDDEN, self.dino_bank.bank, cfg["candidates"])
        scores = heading_scores(similarity, F.normalize(f["model_heading"], dim=1), self.dino_bank.bank, ids,
                                cfg["heading_weight"])
        center, weights = weighted_position(scores, locs, cfg["temperature"])
        spread = candidate_spread_m(locs, center, weights, self.frame.scale_m)
        return {"center": center, "confidence": visual_confidence(visual.amax(dim=1)), "spread": spread,
                "similarity": similarity, "ids": ids}

    @staticmethod
    def gate_weight(gate, radius_m, cap):
        return cap * gate["confidence"] * (1 - gate["spread"] / radius_m).clamp(0, 1)

    def salad_dual_rerank(self, split, dino_bank=None, salad_bank=None, cfg=MAIN, dino_heading=None,
                          salad_heading=None, ids=None):
        """Main's final variant: SALAD shortlist, DINO + SALAD heading/patch rerank averaged."""
        f = self.f[split]
        dino_bank, salad_bank = dino_bank or self.dino_bank, salad_bank or self.salad_bank
        dino_heading = f["model_heading"] if dino_heading is None else dino_heading
        salad_heading = f["salad_heading"] if salad_heading is None else salad_heading
        dino_query = descriptor(f["dino"], HIDDEN)
        salad_query = F.normalize(f["salad"].float(), dim=1)
        dino_proto, _ = dino_bank.similarities(dino_query)
        salad_proto, salad_scores = salad_bank.similarities(salad_query)
        if ids is None:
            ids = salad_scores.topk(cfg["candidates"], dim=1).indices
        d = dino_bank.rerank(dino_query, f["dino"][:, 6 * HIDDEN:], dino_heading, dino_proto, ids, cfg)
        s = salad_bank.rerank(salad_query, f["salad_patches"], salad_heading, salad_proto, ids, cfg)
        return weighted_position((d + s) / 2, dino_bank.bank[1][ids], cfg["temperature"])[0]

    def calibrate(self, retrieval, gate, truth, rows):
        best = None
        for radius in RADII:
            for cap in CAPS:
                w = self.gate_weight(gate, radius, cap)
                pos = self.f["validation"]["regression"].lerp(retrieval, w[:, None])
                mean = errors_m(pos[rows], truth[rows], self.frame).mean()
                if best is None or mean < best[0]:
                    best = (mean, radius, cap)
        return best[1], best[2]

    def gated(self, retrieval, *, cross_session):
        """Blend regression and retrieval with main's gate; cross_session fits it on the other session."""
        gate = self.gate_inputs("validation")
        truth = self.f["validation"]["xy"]
        out = torch.empty_like(retrieval)
        fits = {}
        groups = ({name: np.flatnonzero(self.val_sessions == name) for name in np.unique(self.val_sessions)}
                  if cross_session else {"all": np.arange(len(truth))})
        for name, rows in groups.items():
            fit_rows = np.flatnonzero(self.val_sessions != name) if cross_session else rows
            radius, cap = self.calibrate(retrieval, gate, truth, fit_rows)
            w = self.gate_weight(gate, radius, cap)
            out[rows] = self.f["validation"]["regression"].lerp(retrieval, w[:, None])[rows]
            fits[name] = (radius, cap)
        return out, fits

    # ---- v4 lookup over individual images ---------------------------------------------------------
    def fingerprint(self, split, kind, geo_weight=0.5):
        f = self.f[split]
        if kind == "salad":
            return F.normalize(f["salad"].float(), dim=1)
        if kind == "dino-cls-gem":
            return descriptor(f["dino"], HIDDEN)
        parts = [F.normalize(f["dino"][:, a * HIDDEN:b * HIDDEN], dim=1) for a, b in ((0, 1), (1, 5), (5, 6))]
        fp = F.normalize(torch.cat(parts, dim=1), dim=1)
        if geo_weight:
            fp = F.normalize(torch.cat((fp, geo_weight * F.normalize(f["shared"], dim=1)), dim=1), dim=1)
        return fp

    def knn(self, sim, k=10, temperature=0.005, video_penalty=0.03, heading=None, heading_bonus=0.0,
            db="training"):
        f = self.f[db]
        sim = sim - video_penalty * f["is_video_frame"].float()[None, :]
        if heading_bonus:
            sim = sim + heading_bonus * (heading.float() @ f["heading"].T)
        top, index = sim.double().topk(k, dim=1)
        weights = torch.softmax(top / temperature, dim=1)
        return (weights.unsqueeze(-1) * f["xy"][index]).sum(dim=1)


def photo_first_bank(bank, samples, frame, vectors, is_video, photo_locations=False):
    """v4 lesson: video frames are a different domain and crowd out same-spot photos. Rebuild main's
    (10 m anchor, compass bin) prototypes from photos wherever a bin has any, and from video otherwise.
    With photo_locations, an anchor that has photos sits at their mean position."""
    positions, anchor_members, groups = group_training_views(samples, frame, 10, 8)
    directions = torch.tensor([s.heading for s in samples], dtype=vectors.dtype)
    members = []
    for indices in groups.values():
        photos = [i for i in indices if not is_video[i]]
        members.append(photos or indices)
    prototypes = F.normalize(torch.stack([vectors[m].mean(dim=0) for m in members]), dim=1)
    headings = F.normalize(torch.stack([directions[m].mean(dim=0) for m in members]), dim=1)
    locations = bank.bank[1]
    if photo_locations:
        locations = locations.clone()
        for anchor, indices in anchor_members.items():
            photos = [i for i in indices if not is_video[i]]
            if photos:
                locations[anchor] = positions[photos].mean(dim=0)
    new = copy.copy(bank)
    new.bank = (bank.bank[0], locations, prototypes, headings)
    return new


def pca_similarity(query, database, width, seed=5190):
    """Cosine similarity after projecting L2-normalized SALAD descriptors on the database's top PCA axes."""
    query, database = F.normalize(query.float(), dim=1), F.normalize(database.float(), dim=1)
    centre = database.mean(dim=0)
    torch.manual_seed(seed)
    _, _, basis = torch.pca_lowrank(database - centre, q=width, center=False)
    return F.normalize((query - centre) @ basis, dim=1) @ F.normalize((database - centre) @ basis, dim=1).T


def candidate_variants(s, radius, cap):
    """The variants carried into cross-validation, for a Setup whose 'validation' is the query set."""
    q, tr = s.f["validation"], s.f["training"]
    reg, reg_salad = q["regression"], q["salad_position"]
    gate = s.gate_inputs("validation")
    gate_w = s.gate_weight(gate, radius, cap)[:, None]
    dual = s.salad_dual_rerank("validation")
    sim_dino = s.fingerprint("validation", "dino") @ s.fingerprint("training", "dino").T
    sim_salad = s.fingerprint("validation", "salad") @ s.fingerprint("training", "salad").T
    heading = q["dedicated SALAD"]
    v4 = reg.lerp(s.knn(sim_dino, heading=q["dedicated DINO"], heading_bonus=0.03), 0.8)
    shipped = reg.lerp(dual, gate_w)
    out = {
        "main as shipped": shipped,
        "main, fixed w=0.8": reg.lerp(dual, 0.8),
        "main, retrieval only (w=1)": dual,
        "v4": v4,
    }
    for t, lam, delta in ((0.01, 0.0, 0.03), (0.01, 0.01, 0.03), (0.01, 0.03, 0.03), (0.005, 0.03, 0.03),
                          (0.01, 0.03, 0.0), (0.01, 0.03, 0.1)):
        look = s.knn(sim_salad, temperature=t, video_penalty=delta, heading=heading, heading_bonus=lam)
        for w in (0.8, 0.9, 1.0):
            out[f"SALAD k-NN T={t} heading={lam} video={delta}, w={w}"] = reg.lerp(look, w)
    look = s.knn((sim_dino + sim_salad) / 2, temperature=0.01, heading=heading, heading_bonus=0.03)
    out["k-NN DINO+SALAD T=0.01 heading=0.03, w=0.9"] = reg.lerp(look, 0.9)
    for width in (512, 1024):
        sim = pca_similarity(q["salad"], tr["salad"], width)
        look = s.knn(sim, temperature=0.01, heading=heading, heading_bonus=0.03)
        for w in (0.8, 0.9, 1.0):
            out[f"ONE BACKBONE: SALAD PCA-{width} k-NN T=0.01 heading=0.03, SALAD regression, w={w}"] =                 reg_salad.lerp(look, w)
    return out


def bootstrap(diff, attempts, seed=5190, draws=4000):
    groups = [np.flatnonzero(attempts == a) for a in np.unique(attempts)]
    rng = np.random.default_rng(seed)
    boots = [diff[np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])].mean()
             for _ in range(draws)]
    return np.percentile(boots, [2.5, 97.5])


def summary(name, err, sessions):
    a, b = (err[sessions == s].mean() for s in sorted(set(sessions)))
    return {"variant": name, "mean": err.mean(), "median": float(np.median(err)),
            "p90": float(np.percentile(err, 90)), "session_1": a, "session_2": b}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/baseline-repro/checkpoint.pt"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed-session-holdout"))
    parser.add_argument("--output", type=Path, default=Path("runs/main-plus-v4"))
    args = parser.parse_args()
    s = Setup(args.checkpoint, args.data_dir, args.output, args.output / "salad-gps-heads.pt")
    val = s.f["validation"]
    truth = val["xy"]
    results, per_image = [], {}

    def record(name, positions):
        err = errors_m(positions, truth, s.frame)
        per_image[name] = err
        results.append(summary(name, err, s.val_sessions))
        r = results[-1]
        print(f"{name:55s} {r['mean']:6.2f} {r['median']:6.2f} {r['p90']:6.2f}   "
              f"({r['session_1']:.2f} / {r['session_2']:.2f})", flush=True)

    print(f"{'variant':55s}   mean    p50    p90   (sessions)")
    record("regression (stand-in, sqrt balanced)", val["regression"])
    gate = s.gate_inputs("validation")
    proto = gate["center"]
    record("main: prototype retrieval alone", proto)
    pos, fits = s.gated(proto, cross_session=False)
    record(f"main: prototype + gate, in-sample {fits}", pos)
    dual = s.salad_dual_rerank("validation")
    record("main: SALAD dual rerank alone", dual)
    # As shipped: the SALAD export reuses the gate fitted (on both sessions) for prototype retrieval.
    radius, cap = fits["all"]
    shipped = val["regression"].lerp(dual, s.gate_weight(gate, radius, cap)[:, None])
    record("MAIN AS SHIPPED: SALAD dual rerank, prototype gate", shipped)
    pos, fits = s.gated(dual, cross_session=False)
    record(f"main: SALAD dual rerank + gate, in-sample {fits}", pos)
    pos, fits = s.gated(dual, cross_session=True)
    record(f"main: SALAD dual rerank + gate, cross-session {fits}", pos)
    reg, tr = val["regression"], s.f["training"]
    shipped_w = s.gate_weight(gate, radius, cap)[:, None]
    print(f"shipped gate: radius {radius} m, cap {cap}; mean retrieval weight {shipped_w.mean():.3f}, "
          f"zero for {(shipped_w == 0).float().mean():.0%} of photos")

    print("\n-- v4 lesson 1: retrieval deserves a high fixed weight --")
    for w in (0.6, 0.7, 0.8, 0.9, 1.0):
        record(f"dual rerank, fixed w={w}", reg.lerp(dual, w))

    print("\n-- v4 lesson 2: video frames crowd out photos --")
    is_video = tr["is_video_frame"]
    train = s.samples["training"]
    banks = {}
    for located in (False, True):
        db = photo_first_bank(s.dino_bank, train, s.frame, descriptor(tr["dino"], HIDDEN), is_video, located)
        sb = photo_first_bank(s.salad_bank, train, s.frame, F.normalize(tr["salad"].float(), dim=1), is_video,
                              located)
        banks[located] = (db, sb)
        moved = s.salad_dual_rerank("validation", db, sb)
        record(f"photo-first prototypes, photo locations={located}, shipped gate", reg.lerp(moved, shipped_w))
        record(f"photo-first prototypes, photo locations={located}, w=0.8", reg.lerp(moved, 0.8))

    print("\n-- v4 lesson 3: a dedicated heading predictor --")
    photos = ~is_video
    predict_dino, _ = train_heading(tr["dino"][:, :6 * HIDDEN], tr["heading"], "bins", 4, 60, photos)
    predict_salad, _ = train_heading(tr["salad_pooled"].float(), tr["heading"], "bins", 4, 60, photos)
    headings = {"model head": val["model_heading"], "SALAD head": val["salad_heading"],
                "dedicated DINO": predict_dino(val["dino"][:, :6 * HIDDEN]),
                "dedicated SALAD": predict_salad(val["salad_pooled"].float())}
    true = val["heading"]
    for name, h in headings.items():
        error = torch.rad2deg(torch.acos((F.normalize(h.float(), dim=1) * true).sum(1).clamp(-1, 1))).numpy()
        print(f"  heading {name:16s}: median {np.median(error):5.1f} deg, within 45 deg {np.mean(error <= 45):.0%}")
    torch.save({k: v for k, v in headings.items()}, args.output / "validation_headings.pt")
    val["dedicated DINO"], val["dedicated SALAD"] = headings["dedicated DINO"], headings["dedicated SALAD"]
    with torch.no_grad():
        val["salad_position"] = s.salad_head(val["salad_pooled"])["position"].double()
    for dname, sname in (("dedicated DINO", "dedicated SALAD"), ("dedicated SALAD", "dedicated SALAD")):
        moved = s.salad_dual_rerank("validation", dino_heading=headings[dname], salad_heading=headings[sname])
        record(f"dual rerank with {dname} / {sname} heading, shipped gate", reg.lerp(moved, shipped_w))
        record(f"dual rerank with {dname} / {sname} heading, w=0.8", reg.lerp(moved, 0.8))

    print("\n-- v4 lesson 4: k-NN over individual images (k=10, T=0.005, video -0.03) --")
    sims = {"dino": s.fingerprint("validation", "dino") @ s.fingerprint("training", "dino").T,
            "salad": s.fingerprint("validation", "salad") @ s.fingerprint("training", "salad").T}
    for name, sim in sims.items():
        top = sim.topk(10, dim=1).values
        print(f"  {name} similarity: top-1 median {top[:, 0].median():.3f}, top-10 median {top[:, -1].median():.3f}")
    sims["dino+salad"] = (sims["dino"] + sims["salad"]) / 2
    best_head = headings["dedicated SALAD"]
    for name, sim in sims.items():
        for temperature in (0.005, 0.01):
            for bonus in (0.0, 0.01, 0.03):
                look = s.knn(sim, temperature=temperature, heading=best_head, heading_bonus=bonus)
                record(f"k-NN {name}, T={temperature}, heading bonus {bonus}: alone", look)
                record(f"k-NN {name}, T={temperature}, heading bonus {bonus}: w=0.8", reg.lerp(look, 0.8))
    v4 = reg.lerp(s.knn(sims["dino"], heading=headings["dedicated DINO"], heading_bonus=0.03), 0.8)
    record("v4 as shipped (DINO fingerprint, dedicated DINO heading 0.03, w=0.8)", v4)

    print("\n-- size budget: one ViT-B/14 backbone (no DINOv2-S), PCA-reduced SALAD descriptors --")
    with torch.no_grad():
        reg_salad = s.salad_head(val["salad_pooled"])["position"].double()
    record("SALAD heads regression alone (epoch picked on validation, as main)", reg_salad)
    database = F.normalize(tr["salad"].float(), dim=1)
    centre = database.mean(dim=0)
    torch.manual_seed(5190)
    _, _, basis = torch.pca_lowrank(database - centre, q=1024, center=False)
    query = F.normalize(val["salad"].float(), dim=1)
    for width in (256, 512, 1024):
        project = basis[:, :width]
        sim = F.normalize((query - centre) @ project, dim=1) @ F.normalize((database - centre) @ project, dim=1).T
        for temperature in (0.005, 0.01, 0.02):
            look = s.knn(sim, temperature=temperature, heading=headings["dedicated SALAD"], heading_bonus=0.01)
            record(f"SALAD PCA-{width} k-NN T={temperature}: w=0.8 with SALAD regression", reg_salad.lerp(look, 0.8))
            record(f"SALAD PCA-{width} k-NN T={temperature}: w=0.8 with DINO regression", reg.lerp(look, 0.8))

    print("\n-- ensemble --")
    record("mean of main as shipped and v4", (shipped + v4) / 2)

    print("\n-- CV candidates (same code path as experiments/main_plus_v4/main_plus_v4_cv.py) --")
    (args.output / "gate_fit.json").write_text(json.dumps({"radius_m": radius, "max_weight": cap}) + "\n")
    candidates = candidate_variants(s, radius, cap)
    for name, positions in candidates.items():
        record(f"CV candidate: {name}", positions)
    reference = errors_m(candidates["main as shipped"], truth, s.frame)
    for name, positions in candidates.items():
        diff = errors_m(positions, truth, s.frame) - reference
        lo, hi = bootstrap(diff, s.val_attempts)
        print(f"  {name:50s} {diff.mean():+6.2f} m vs main as shipped [{lo:+.2f}, {hi:+.2f}]")

    (args.output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    torch.save(per_image, args.output / "per_image.pt")


if __name__ == "__main__":
    main()
