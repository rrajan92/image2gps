"""Evaluate geographic post-processing on saved GPS predictions, without neural inference.

Validation selects a method; --split test applies only the frozen validation choices.
Dependencies: numpy and matplotlib. Input files are never edited.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np


EARTH_RADIUS_M = 6_371_008.8  # Same radius as image2gps.data.distance_m.
DEFAULT_BOUNDS = (39.95030, -75.19275, 39.95295, -75.18995)
MODELS = ("gps-only", "hard-zone-40m", "soft-zone-40m")
ALPHAS = (0.25, 0.50, 0.75, 1.00)
METHODS = [("none", 0.0)] + [
    (kind, alpha) for kind in ("boundary", "walkway", "polygon") for alpha in ALPHAS
]
SESSIONS = {
    "2026-11-14_cloudy-evening_A": 368,
    "2026-11-19_sunny-afternoon_B": 216,
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def method_id(kind, alpha):
    return "none" if kind == "none" else f"{kind}-{alpha:.2f}"


def distance_m(a, b):
    """Great-circle distance in meters; inputs [..., (latitude, longitude)]."""
    a, b = np.deg2rad(a), np.deg2rad(b)
    dlat = b[..., 0] - a[..., 0]
    dlon = (b[..., 1] - a[..., 1] + np.pi) % (2 * np.pi) - np.pi
    h = np.sin(dlat / 2)**2 + np.cos(a[..., 0]) * np.cos(b[..., 0]) * np.sin(dlon / 2)**2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


class LocalFrame:
    """Fixed, map-defined local east/north frame in meters (not learned from labels)."""
    def __init__(self, bounds):
        south, west, north, east = bounds
        if not (-90 < south < north < 90 and -180 <= west < east <= 180):
            raise ValueError("Invalid south, west, north, east rectangle.")
        self.origin = np.array([(south + north) / 2, (west + east) / 2])
        self.factors = np.array([1.0, np.cos(np.deg2rad(self.origin[0]))]) * (
            np.pi / 180 * EARTH_RADIUS_M
        )
        self.lo = self.encode([south, west])
        self.hi = self.encode([north, east])

    def encode(self, gps):
        return ((np.asarray(gps, dtype=np.float64) - self.origin) * self.factors)[..., ::-1]

    def decode(self, xy):
        return np.asarray(xy, dtype=np.float64)[..., ::-1] / self.factors + self.origin


def clip_segment(a, b, lo, hi):
    """Clip a continuous segment to an axis-aligned rectangle, or return None."""
    delta = b - a
    low, high = 0.0, 1.0
    for j in range(2):
        if abs(delta[j]) < 1e-12:
            if a[j] < lo[j] or a[j] > hi[j]:
                return None
        else:
            t0, t1 = sorted(((lo[j] - a[j]) / delta[j], (hi[j] - a[j]) / delta[j]))
            low, high = max(low, t0), min(high, t1)
            if high <= low:
                return None
    start, end = a + low * delta, a + high * delta
    if np.linalg.norm(end - start) < 1e-8:
        return None
    return np.clip(start, lo, hi), np.clip(end, lo, hi)


class Projection:
    def __init__(self, map_path, bounds):
        self.frame = LocalFrame(bounds)
        self.features = json.loads(map_path.read_text(encoding="utf-8"))["features"]
        segments = []
        paths = 0
        for feature in self.features:
            if feature.get("properties", {}).get("kind") != "path":
                continue
            geom = feature["geometry"]
            if geom["type"] == "LineString":
                lines = [geom["coordinates"]]
            elif geom["type"] == "MultiLineString":
                lines = geom["coordinates"]
            else:
                raise ValueError(f"Unexpected path geometry: {geom['type']}")
            added = False
            for line in lines:
                gps = np.asarray(line, dtype=float)[:, :2][:, ::-1]
                if not np.isfinite(gps).all():
                    raise ValueError("Nonfinite map coordinates.")
                xy = self.frame.encode(gps)
                for a, b in zip(xy[:-1], xy[1:]):
                    clipped = clip_segment(a, b, self.frame.lo, self.frame.hi)
                    if clipped is not None:
                        segments.append(clipped)
                        added = True
            paths += int(added)
        if not segments:
            raise ValueError("No eligible path segments inside the supplied rectangle.")
        self.segments = np.asarray(segments, dtype=float)
        self.starts = self.segments[:, 0]
        self.delta = self.segments[:, 1] - self.starts
        self.squared_lengths = np.einsum("ij,ij->i", self.delta, self.delta)
        self.path_count = paths

    def nearest_walkway(self, xy):
        xy = np.atleast_2d(xy)
        offset = xy[:, None, :] - self.starts[None, :, :]
        t = np.clip(np.einsum("nsi,si->ns", offset, self.delta) / self.squared_lengths, 0, 1)
        candidates = self.starts[None, :, :] + t[..., None] * self.delta[None, :, :]
        squared = np.sum((candidates - xy[:, None, :])**2, axis=-1)
        # Stable tie breaking: first segment in the source map.
        return candidates[np.arange(len(xy)), squared.argmin(axis=1)]

    def apply(self, gps, kind, alpha):
        gps = np.atleast_2d(np.asarray(gps, dtype=float))
        if kind == "none":
            return gps.copy()
        xy = self.frame.encode(gps)
        if kind == "boundary":
            target = np.clip(xy, self.frame.lo, self.frame.hi)
        elif kind == "walkway":
            target = self.nearest_walkway(xy)
        else:
            raise ValueError(kind)
        result = self.frame.decode(xy + alpha * (target - xy))
        if kind == "boundary":
            # Do not even introduce floating-point roundoff for interior predictions.
            unchanged = np.all(target == xy, axis=1)
            result[unchanged] = gps[unchanged]
        return result

    def outside(self, gps):
        xy = self.frame.encode(gps)
        return np.any((xy < self.frame.lo - 1e-7) | (xy > self.frame.hi + 1e-7), axis=1)



def cross(a, b, c):
    d, e = b-a, c-a
    return float(d[0]*e[1]-d[1]*e[0])


def on_segment(a, b, p):
    return (abs(cross(a,b,p)) <= 1e-8 and
            np.all(p >= np.minimum(a,b)-1e-8) and np.all(p <= np.maximum(a,b)+1e-8))


def intersects(a,b,c,d):
    u,v,w,z = cross(a,b,c),cross(a,b,d),cross(c,d,a),cross(c,d,b)
    return ((u*v<0 and w*z<0) or on_segment(a,b,c) or on_segment(a,b,d)
            or on_segment(c,d,a) or on_segment(c,d,b))


class PolygonProjection(Projection):
    """Union of exactly the manually drawn polygons; no path buffering or labels."""
    def __init__(self, map_path, bounds, polygon_path):
        super().__init__(map_path, bounds)
        data = json.loads(polygon_path.read_text(encoding="utf-8-sig"))
        if data.get("type") != "FeatureCollection" or not data.get("features"):
            raise ValueError("Export at least one walkable polygon from the editor.")
        self.polygons = []
        for i, f in enumerate(data["features"], 1):
            g = f.get("geometry", {})
            if g.get("type") != "Polygon" or len(g.get("coordinates", [])) != 1:
                raise ValueError(f"Region {i}: expected a single-ring Polygon.")
            ring = np.asarray(g["coordinates"][0], dtype=float)
            if (ring.ndim != 2 or ring.shape[1] != 2 or len(ring)<4 or
                    not np.isfinite(ring).all() or not np.array_equal(ring[0],ring[-1])):
                raise ValueError(f"Region {i}: invalid or unclosed longitude/latitude ring.")
            points = self.frame.encode(ring[:-1, ::-1])
            if np.any(points<self.frame.lo-1e-6) or np.any(points>self.frame.hi+1e-6):
                raise ValueError(f"Region {i}: vertices outside survey rectangle.")
            # Snap only tiny roundoff at the rectangle edge.
            points = np.clip(points,self.frame.lo,self.frame.hi)
            following = np.roll(points,-1,axis=0)
            if np.any(np.linalg.norm(following-points,axis=1)<0.01):
                raise ValueError(f"Region {i}: duplicate or near-duplicate vertices.")
            area = abs(np.sum(points[:,0]*following[:,1]-points[:,1]*following[:,0]))/2
            if area<0.05:
                raise ValueError(f"Region {i}: area too small.")
            n=len(points)
            for j in range(n):
                a,b=points[j],following[j]
                prev=points[j-1]
                if abs(cross(prev,a,b))<1e-8 and np.dot(prev-a,b-a)>0:
                    raise ValueError(f"Region {i}: an edge doubles back.")
                for k in range(j+1,n):
                    if k==j+1 or (j==0 and k==n-1):
                        continue
                    if intersects(a,b,points[k],following[k]):
                        raise ValueError(f"Region {i}: self-intersecting polygon.")
            self.polygons.append(points)
        self.p_starts=np.concatenate(self.polygons)
        self.p_ends=np.concatenate([np.roll(p,-1,axis=0) for p in self.polygons])
        self.p_delta=self.p_ends-self.p_starts
        self.p_length=np.einsum("ij,ij->i",self.p_delta,self.p_delta)
        self.p_offsets=np.r_[0,np.cumsum([len(p) for p in self.polygons])[:-1]]
        self.p_vertical=self.p_delta[:,1]
        self.p_safe_vertical=np.where(self.p_vertical==0,1.,self.p_vertical)

    def polygon_targets(self, xy):
        # A point in any region is feasible. For an exterior point, the
        # nearest point on any polygon boundary is the nearest point in the union.
        targets, memberships = [], []
        for start in range(0,len(xy),64):
            q=xy[start:start+64]
            offset=q[:,None,:]-self.p_starts[None,:,:]
            t=np.clip(np.einsum("nsi,si->ns",offset,self.p_delta)/self.p_length,0,1)
            candidates=self.p_starts[None,:,:]+t[...,None]*self.p_delta[None,:,:]
            squared=np.sum((candidates-q[:,None,:])**2,axis=-1)
            nearest=squared.argmin(axis=1)
            target=candidates[np.arange(len(q)),nearest].copy()
            y=q[:,1,None]
            crosses=((self.p_starts[:,1]>y)!=(self.p_ends[:,1]>y))
            x_intersection=self.p_starts[:,0]+(y-self.p_starts[:,1])*self.p_delta[:,0]/self.p_safe_vertical
            crosses &= q[:,0,None]<x_intersection
            in_ring=np.add.reduceat(crosses.astype(np.int32),self.p_offsets,axis=1)%2
            inside=in_ring.any(axis=1)|(squared[np.arange(len(q)),nearest]<=1e-12)
            target[inside]=q[inside]
            targets.append(target)
            memberships.append(inside)
        return np.concatenate(targets),np.concatenate(memberships)

    def inside_walkable(self,gps):
        return self.polygon_targets(self.frame.encode(np.atleast_2d(gps)))[1]

    def apply(self,gps,kind,alpha):
        if kind!="polygon":
            return super().apply(gps,kind,alpha)
        gps=np.atleast_2d(np.asarray(gps,dtype=float))
        xy=self.frame.encode(gps)
        target,inside=self.polygon_targets(xy)
        result=self.frame.decode(xy+alpha*(target-xy))
        result[inside]=gps[inside]
        return result


def read_predictions(path, expected_n):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != expected_n:
        raise ValueError(f"{path}: expected {expected_n} rows, got {len(rows)}")
    by_name = {r["image"].replace("\\", "/"): r for r in rows}
    if len(by_name) != expected_n:
        raise ValueError(f"{path}: duplicate image IDs")
    names = sorted(by_name)
    truth = np.asarray([[float(by_name[n][x]) for x in ("latitude", "longitude")] for n in names])
    predicted = np.asarray([
        [float(by_name[n][x]) for x in ("predicted_latitude", "predicted_longitude")] for n in names
    ])
    for gps in (truth, predicted):
        if not np.isfinite(gps).all() or (np.abs(gps) > [90, 180]).any():
            raise ValueError(f"{path}: invalid coordinates")
    errors = distance_m(predicted, truth)
    saved_errors = np.asarray([float(by_name[n]["error_m"]) for n in names])
    np.testing.assert_allclose(errors, saved_errors, rtol=1e-7, atol=1e-5,
                               err_msg=f"Saved baseline errors disagree: {path}")
    return names, truth, predicted


def session_name(name, split):
    if split == "test":
        return "provided-test"
    for session in SESSIONS:
        if session in name.split("/"):
            return session
    raise ValueError(f"Unknown validation session: {name}")


def statistics(errors, raw, moved, outside):
    delta = errors - raw
    return dict(
        n=int(len(errors)), mean_m=float(errors.mean()), median_m=float(np.median(errors)),
        std_m=float(errors.std(ddof=0)), p90_m=float(np.percentile(errors, 90)),
        within_10m_pct=float(100 * (errors <= 10).mean()),
        within_25m_pct=float(100 * (errors <= 25).mean()),
        improved_pct=float(100 * (delta < -1e-6).mean()),
        worsened_pct=float(100 * (delta > 1e-6).mean()),
        unchanged_pct=float(100 * (np.abs(delta) <= 1e-6).mean()),
        mean_error_change_m=float(delta.mean()),
        mean_moved_m=float(moved.mean()),
        changed_count=int((moved > 1e-6).sum()),
        outside_after_count=int(outside.sum()),
    )


def benchmark_projection(projector, gps, kind, alpha, repeats):
    """Steady-state CPU post-processing only; one prediction per call."""
    for p in gps[:5]:
        projector.apply(p, kind, alpha)
    samples = []
    for _ in range(repeats):
        for p in gps:
            start = time.perf_counter_ns()
            projector.apply(p, kind, alpha)
            samples.append((time.perf_counter_ns() - start) / 1e6)
    return float(np.mean(samples)), float(np.percentile(samples, 90))


def plot_results(out, rows, models, split):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    if split == "validation":
        ids = [method_id(*m) for m in METHODS]
        labels = ["Raw"] + [f"{k} {a:g}" for k in ("B", "W", "P") for a in ALPHAS]
        for ax, metric, title in zip(axes, ("mean_m", "median_m"), ("Mean error", "Median error")):
            x = np.arange(len(ids))
            width = 0.8 / len(models)
            for j, model in enumerate(models):
                by_id = {r["method"]: r for r in rows if r["model"] == model}
                ax.bar(x + (j - (len(models)-1)/2)*width,
                       [by_id[m][metric] for m in ids], width, label=model)
            ax.set(xticks=x, xticklabels=labels, ylabel="GPS error (m)", title=title)
            ax.tick_params(axis="x", labelrotation=35)
            ax.grid(axis="y", alpha=.25)
            ax.set_axisbelow(True)
        axes[0].legend()
        fig.suptitle("Validation projection ablation — B: boundary, W: walkway, P: polygon")
    else:
        for ax, metric, title in zip(axes, ("mean_m", "median_m"), ("Mean error", "Median error")):
            x = np.arange(len(models))
            raw, selected = [], []
            for model in models:
                subset = [r for r in rows if r["model"] == model]
                raw.append(subset[0][metric])
                selected.append(subset[-1][metric])
            ax.bar(x-.18, raw, .36, label="Raw")
            ax.bar(x+.18, selected, .36, label="Frozen validation choice")
            ax.set(xticks=x, xticklabels=models, ylabel="GPS error (m)", title=title)
            ax.grid(axis="y", alpha=.25)
            ax.set_axisbelow(True)
        axes[0].legend()
        fig.suptitle("Provided test photos — no test-based selection")
    fig.savefig(out / "error_comparison.png", dpi=160)
    plt.close(fig)


def draw_base(ax, projector):
    from matplotlib.collections import LineCollection, PolyCollection
    from matplotlib.patches import Rectangle
    buildings, parks, roads = [], [], []
    for f in projector.features:
        kind = f.get("properties", {}).get("kind")
        geom = f.get("geometry", {})
        if kind in ("building", "park") and geom.get("type") == "Polygon":
            xy = projector.frame.encode(np.asarray(geom["coordinates"][0])[:, :2][:, ::-1])
            (buildings if kind == "building" else parks).append(xy)
        elif kind == "road" and geom.get("type") == "LineString":
            roads.append(projector.frame.encode(np.asarray(geom["coordinates"])[:, :2][:, ::-1]))
    ax.add_collection(PolyCollection(parks, facecolor="#e6eee1", edgecolor="none", zorder=0))
    ax.add_collection(PolyCollection(buildings, facecolor="#dadee2", edgecolor="none", zorder=0))
    ax.add_collection(LineCollection(roads, colors="#e5e7eb", linewidths=1.8, zorder=1))
    ax.add_collection(LineCollection(projector.segments, colors="#718096", linewidths=1, zorder=2))
    ax.add_collection(PolyCollection(projector.polygons, facecolor="#0f766e", edgecolor="#0f766e", alpha=.22, zorder=2))
    lo, hi = projector.frame.lo, projector.frame.hi
    ax.add_patch(Rectangle(lo, *(hi-lo), fill=False, edgecolor="#334155", linestyle="--", lw=1.2))
    ax.set_aspect("equal")
    ax.set(xlabel="East (m)", ylabel="North (m)")


def plot_maps(out, projector, data, selected, models, split):
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    fig, axes = plt.subplots(1, len(models), figsize=(5.3*len(models), 6.5),
                             squeeze=False, constrained_layout=True)
    for ax, model in zip(axes[0], models):
        truth, raw, projected = data[model]
        draw_base(ax, projector)
        truth, raw, projected = [projector.frame.encode(p) for p in (truth, raw, projected)]
        moved = np.linalg.norm(projected-raw, axis=1) > 1e-6
        ax.add_collection(LineCollection(np.stack([raw[moved], projected[moved]], axis=1),
                                         colors="#7c3aed", alpha=.35, linewidths=.6))
        ax.scatter(truth[:,0], truth[:,1], s=8, c="#0f766e", alpha=.65, label="Measured GPS", zorder=3)
        ax.scatter(raw[:,0], raw[:,1], s=8, c="#ea580c", alpha=.48, label="Raw", zorder=4)
        ax.scatter(projected[moved,0], projected[moved,1], s=10, c="#6d28d9", alpha=.65,
                   label="Moved predictions", zorder=5)
        all_xy = np.vstack([truth, raw, projected, projector.frame.lo, projector.frame.hi])
        lo, hi = all_xy.min(axis=0)-12, all_xy.max(axis=0)+12
        ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]),
               title=f"{model}\n{selected[model]['method']}")
    axes[0,0].legend(loc="best", fontsize=8)
    fig.suptitle(f"{split.capitalize()}: raw and selected projection (map: OpenStreetMap contributors)")
    fig.savefig(out / "prediction_maps.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path(__file__).resolve().parent / "inputs")
    parser.add_argument("--walkable", type=Path, required=True, help="Manually exported walkable GeoJSON.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--selection", type=Path, help="Frozen selection.json from the validation run.")
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--bounds", type=float, nargs=4, default=DEFAULT_BOUNDS,
                        metavar=("SOUTH", "WEST", "NORTH", "EAST"))
    parser.add_argument("--timing-repeats", type=int, default=3)
    args = parser.parse_args()
    if args.timing_repeats < 1 or len(set(args.models)) != len(args.models):
        parser.error("Positive timing repeats and unique model names required.")
    if any(Path(m).name != m or m in (".", "..") for m in args.models):
        parser.error("Model names must be input subdirectory names.")
    if (args.split == "test") != bool(args.selection):
        parser.error("Use --selection only with --split test, and always specify it for test.")
    if args.output.exists():
        raise FileExistsError("Choose a fresh output directory; existing results will not be overwritten.")
    if args.output.resolve().is_relative_to(args.inputs.resolve()):
        raise ValueError("Output cannot be inside the input directory.")

    map_path = args.inputs / "campus.geojson"
    projector = PolygonProjection(map_path, args.bounds, args.walkable)
    fingerprint = dict(
        map_sha256=sha(map_path), walkable_sha256=sha(args.walkable), bounds=list(args.bounds),
        script_sha256=sha(Path(__file__)),
        validation_sha256={m: sha(args.inputs/m/"validation_predictions.csv") for m in args.models},
    )
    selection = None
    if args.selection:
        selection = json.loads(args.selection.read_text(encoding="utf-8"))
        if selection["fingerprint"] != fingerprint or selection["models"] != args.models:
            raise ValueError("Frozen selection does not match these inputs, script, bounds, or models.")

    expected_n = 584 if args.split == "validation" else 10
    loaded = {}
    for model in args.models:
        path = args.inputs / model / f"{args.split}_predictions.csv"
        names, truth, raw = read_predictions(path, expected_n)
        if loaded:
            first = next(iter(loaded.values()))
            if names != first[0]:
                raise ValueError(f"{model}: image membership differs across models.")
            np.testing.assert_allclose(truth, first[1], rtol=0, atol=1e-10,
                                       err_msg=f"{model}: measured GPS labels differ")
        metrics_path = path.parent / "metrics.json"
        if metrics_path.is_file():
            expected = json.loads(metrics_path.read_text(encoding="utf-8"))[args.split]["location_mean_m"]
            np.testing.assert_allclose(distance_m(raw, truth).mean(), expected, rtol=1e-7, atol=1e-5)
        loaded[model] = names, truth, raw
    sessions = np.asarray([session_name(n, args.split) for n in names])
    if args.split == "validation":
        actual = {s: int((sessions == s).sum()) for s in np.unique(sessions)}
        if actual != SESSIONS:
            raise ValueError(f"Validation session counts differ: {actual}")

    out = args.output
    out.mkdir(parents=True)
    print(f"Map: {projector.path_count} path features; {len(projector.segments)} clipped segments")
    truth_walkable = int(projector.inside_walkable(truth).sum())
    print(f"Walkable geometry: {len(projector.polygons)} regions, {len(projector.p_starts)} edges; {truth_walkable}/{expected_n} measured labels inside (diagnostic only).")
    truth_outside = int(projector.outside(truth).sum())
    print(f"{args.split}: {expected_n} matched images per model; {truth_outside} measured labels outside rectangle")
    if truth_outside:
        print("Note: rectangle does not contain every measured label. Boundary projection can increase error.")
    write_json(out / "geometry.json", dict(
        bounds=list(args.bounds), origin_lat_lon=projector.frame.origin.tolist(),
        path_feature_count=projector.path_count, segment_count=len(projector.segments),
        clipped_path_length_m=float(np.sqrt(projector.squared_lengths).sum()),
        measured_outside_count=truth_outside, measured_inside_walkable_count=truth_walkable,
        walkable_polygons_lat_lon=[projector.frame.decode(p).tolist() for p in projector.polygons],
        map_source="Repository campus.geojson; kind=path only, clipped to rectangle; OSM contributors",
        segments_lat_lon=projector.frame.decode(projector.segments).tolist(),
        fingerprint=fingerprint,
    ))

    rows, session_rows = [], []
    projected_by_model = {}
    winners = {}
    for model, (names, truth, raw) in loaded.items():
        raw_error = distance_m(raw, truth)
        raw_inside = projector.inside_walkable(raw)
        if selection is None:
            methods = METHODS
        else:
            best = selection["per_model"][model]
            chosen = (best["kind"], best["alpha"])
            if chosen not in METHODS:
                raise ValueError(f"Unknown frozen configuration: {chosen}")
            methods = [METHODS[0]] + ([chosen] if chosen != METHODS[0] else [])
        projected_by_model[model] = {}
        previous_time = None
        model_rows = []
        out_model = out / model
        out_model.mkdir()
        for kind, alpha in methods:
            method = method_id(kind, alpha)
            projected = projector.apply(raw, kind, alpha)
            errors, moved = distance_m(projected, truth), distance_m(projected, raw)
            outside = projector.outside(projected)
            if kind == "boundary":
                # Interior coordinates must be unchanged, and full correction must stay inside.
                inside_before = ~projector.outside(raw)
                np.testing.assert_allclose(projected[inside_before], raw[inside_before], atol=1e-12, rtol=0)
                if alpha == 1.0 and outside.any():
                    raise AssertionError("Full boundary projection left a prediction outside.")
            if kind == "walkway" and alpha == 1.0 and outside.any():
                raise AssertionError("Full walkway projection left a prediction outside.")
            projected_inside = projector.inside_walkable(projected)
            if kind == "polygon":
                np.testing.assert_array_equal(projected[raw_inside],raw[raw_inside])
                if alpha==1.0 and not projected_inside.all():
                    raise AssertionError("Full polygon projection left a prediction outside the union.")
            mean_ms, p90_ms = benchmark_projection(projector, raw, kind, alpha, args.timing_repeats)
            if previous_time is None:
                previous_time = mean_ms
            row = dict(model=model, method=method, kind=kind, alpha=alpha,
                       **statistics(errors, raw_error, moved, outside),
                       outside_before_count=int(projector.outside(raw).sum()),
                       inside_walkable_before_count=int(raw_inside.sum()),
                       inside_walkable_after_count=int(projected_inside.sum()),
                       projection_mean_ms=mean_ms, projection_p90_ms=p90_ms,
                       extra_vs_raw_ms=mean_ms-previous_time)
            model_rows.append(row)
            rows.append(row)
            for session in sorted(set(sessions)):
                mask = sessions == session
                session_rows.append(dict(model=model, method=method, session=session,
                    **statistics(errors[mask], raw_error[mask], moved[mask], outside[mask])))
            write_csv(out_model / f"predictions_{method}.csv", [dict(
                image=n, session=sessions[i], latitude=truth[i,0], longitude=truth[i,1],
                raw_predicted_latitude=raw[i,0], raw_predicted_longitude=raw[i,1],
                predicted_latitude=projected[i,0], predicted_longitude=projected[i,1],
                raw_error_m=raw_error[i], error_m=errors[i], error_change_m=errors[i]-raw_error[i],
                moved_m=moved[i],
            ) for i, n in enumerate(names)])
            projected_by_model[model][method] = projected
            print(f"{model:16} {method:14} mean={row['mean_m']:7.3f} m  "
                  f"median={row['median_m']:7.3f} m  delta={row['mean_error_change_m']:+7.3f} m  "
                  f"extra={row['extra_vs_raw_ms']:+.4f} ms")
        # Stable minimum preserves raw first, then earlier weaker choices on exact ties.
        winners[model] = (min(model_rows, key=lambda r: r["mean_m"]) if selection is None
                          else model_rows[-1])

    write_csv(out / "results.csv", rows)
    write_csv(out / "session_results.csv", session_rows)
    if selection is None:
        overall = min(winners.values(), key=lambda r: r["mean_m"])
        write_json(out / "selection.json", dict(models=args.models, fingerprint=fingerprint,
                   criterion="minimum validation mean GPS error; exact ties use earlier configuration",
                   per_model=winners, overall=overall))
        print(f"Validation winner: {overall['model']} / {overall['method']} / {overall['mean_m']:.3f} m")
    else:
        write_json(out / "frozen_test_choices.json", dict(
            selection_sha256=sha(args.selection), validation_overall=selection["overall"],
            test_results=winners))
        print("Test results use frozen validation choices. No new selection was performed.")
    write_json(out / "run_metadata.json", dict(split=args.split, fingerprint=fingerprint,
        prediction_sha256={m: sha(args.inputs/m/f"{args.split}_predictions.csv") for m in args.models},
        timing=dict(repeats=args.timing_repeats, batch_size=1, unit="milliseconds",
                    includes="CPU projection and coordinate conversions; excludes model, load, and scoring",
                    extra_vs_raw_ms="measured method mean minus raw-copy mean; may contain timing noise")))
    plot_results(out, rows, args.models, args.split)
    plot_maps(out, projector, {m: (loaded[m][1], loaded[m][2],
        projected_by_model[m][winners[m]["method"]]) for m in args.models},
        winners, args.models, args.split)
    print(f"DONE: {out.resolve()}")


if __name__ == "__main__":
    main()
