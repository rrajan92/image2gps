"""Generate a self-contained HTML map from the processed manifests and predictions."""

import argparse
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
from string import Template
from tempfile import NamedTemporaryFile


WEB = Path(__file__).resolve().parents[1] / "web"
DEFAULT_DATA = Path("data/processed")
DEFAULT_PREDICTIONS = Path("runs/image2gps/test_predictions.csv")


def number(value):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Invalid number {value!r}")
    return result


def coordinates(row, prefix=""):
    latitude = number(row[prefix + "latitude"])
    longitude = number(row[prefix + "longitude"])
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise ValueError("Latitude or longitude out of range")
    return [latitude, longitude]


def read_points(path, parse_row, *, skip_masked=False):
    with path.open(newline="", encoding="utf-8-sig") as source:
        result = {}
        for line, row in enumerate(csv.DictReader(source), start=2):
            if skip_masked and (row.get("is_valid") or "").strip().lower() == "false":
                continue
            try:
                name = row["image"]
                if not name or name in result:
                    raise ValueError(f"Missing or duplicate image path {name!r}")
                result[name] = {"image": name, **parse_row(row)}
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{path}:{line}: {error}") from error
    return result


def training_point(row):
    heading = row.get("heading_deg")
    return {
        "point": coordinates(row),
        "heading": number(heading) % 360 if heading else None,
        "split": (row.get("split") or "").strip().lower(),
    }


def prediction(row):
    error = number(row["error_m"])
    if error < 0:
        raise ValueError("Prediction error must be nonnegative")
    result = {"prediction": coordinates(row, "predicted_"), "observed": coordinates(row), "error": error}
    if row.get("predicted_heading_deg"):
        result["predicted_heading"] = number(row["predicted_heading_deg"]) % 360
        result["heading_error"] = number(row["heading_error_deg"])
        result["observed_heading"] = number(row["heading_deg"]) % 360
    return result


def attach_predictions(path, samples):
    matched = {}
    if path is None:
        return matched
    for name, prediction_row in read_points(path, prediction).items():
        sample = samples.get(name)
        if sample is None or any(
            not math.isclose(a, b, rel_tol=0, abs_tol=1e-7)
            for a, b in zip(prediction_row.pop("observed"), sample["point"])
        ):
            raise ValueError(f"{path}: stored GPS for {name!r} does not match its manifest")
        if "observed_heading" in prediction_row:
            observed_heading = prediction_row.pop("observed_heading")
            if sample.get("heading") is None or abs(
                (observed_heading - sample["heading"] + 180) % 360 - 180
            ) > 0.001:
                raise ValueError(f"{path}: stored heading for {name!r} does not match its manifest")
        sample.update(prediction_row)
        matched[name] = sample
    return matched


def load_filter_audit(data_dir):
    summary_path = data_dir / "filter_summary.json"
    if not summary_path.is_file():
        return None
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    exclusions = []
    with (data_dir / "exclusions.csv").open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            try:
                point = coordinates(row)
            except (TypeError, ValueError):
                # The audit CSV still records exclusions without plottable coordinates.
                continue
            exclusions.append({
                "image": row["image"],
                "point": point,
                "reason": row["exclusion_reason"],
                "detail": row["detail"],
            })
    return {"bounds": summary["bounds"], "excluded": exclusions}


def script_json(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")


def serve(path, port):

    class MapHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path not in ("/", "/dataset-map.html"):
                self.send_error(404)
                return
            try:
                content = path.read_bytes()
            except OSError:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

    with ThreadingHTTPServer(("127.0.0.1", port), MapHandler) as server:
        print(f"View the map at http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--predictions", type=Path, help="test_predictions.csv from a run")
    parser.add_argument("--validation-predictions", type=Path, help="validation_predictions.csv from the same run")
    parser.add_argument("--output", type=Path, default=Path("data/dataset-map.html"))
    parser.add_argument("--serve", action="store_true", help="serve the map on localhost")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("port must be between 0 and 65535")

    try:
        train = read_points(args.data_dir / "train.csv", training_point, skip_masked=True)
        test = read_points(args.data_dir / "test.csv", lambda row: {"point": coordinates(row)})
        prediction_path = args.predictions
        if prediction_path is None and args.data_dir.resolve() == DEFAULT_DATA.resolve() and DEFAULT_PREDICTIONS.is_file():
            prediction_path = DEFAULT_PREDICTIONS
        validation_path = args.validation_predictions
        if validation_path is None and prediction_path is not None:
            candidate = prediction_path.with_name("validation_predictions.csv")
            if candidate.is_file():
                validation_path = candidate
        validation = {name: point for name, point in train.items() if point["split"] == "validation"}
        if validation:
            attach_predictions(validation_path, validation)
        else:
            validation = attach_predictions(validation_path, train)
        attach_predictions(prediction_path, test)
        if not train and not test:
            raise ValueError("No points found in the processed manifests")

        audit = load_filter_audit(args.data_dir)
        data = {
            "bounds": audit["bounds"] if audit else None,
            "excluded": audit["excluded"] if audit else [],
            "train": [sample for name, sample in train.items() if name not in validation],
            "validation": list(validation.values()),
            "test": list(test.values()),
        }
        vendor = WEB / "vendor"
        html = Template((WEB / "map.html").read_text(encoding="utf-8")).substitute(
            leaflet_css=(vendor / "leaflet.css").read_text(encoding="utf-8"),
            leaflet_js=(vendor / "leaflet.js").read_text(encoding="utf-8"),
            leaflet_license=(vendor / "leaflet.LICENSE").read_text(encoding="utf-8"),
            style=(WEB / "map.css").read_text(encoding="utf-8"),
            script=(WEB / "map.js").read_text(encoding="utf-8"),
            basemap=script_json(json.loads((WEB / "campus.geojson").read_text(encoding="utf-8"))),
            dataset=script_json(data),
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=args.output.parent, delete=False,
        ) as temporary:
            temporary.write(html)
            staged = Path(temporary.name)
        staged.replace(args.output)
        print(f"Map written to {args.output.resolve()}", flush=True)
        if args.serve:
            serve(args.output, args.port)
    except (OSError, ValueError) as error:
        parser.exit(1, f"error: {error}\n")


if __name__ == "__main__":
    main()
