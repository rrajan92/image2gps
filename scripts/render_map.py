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


def read_points(path, parse_row):
    with path.open(newline="", encoding="utf-8-sig") as source:
        result = {}
        for line, row in enumerate(csv.DictReader(source), start=2):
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
    }


def prediction(row):
    error = number(row["error_m"])
    if error < 0:
        raise ValueError("Prediction error must be nonnegative")
    return {"point": coordinates(row, "predicted_"), "observed": coordinates(row), "error": error}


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
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/dataset-map.html"))
    parser.add_argument("--serve", action="store_true", help="serve the map on localhost")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("port must be between 0 and 65535")

    try:
        train = read_points(args.data_dir / "train.csv", training_point)
        test = read_points(args.data_dir / "test.csv", lambda row: {"point": coordinates(row)})
        prediction_path = args.predictions
        if prediction_path is None and args.data_dir.resolve() == DEFAULT_DATA.resolve() and DEFAULT_PREDICTIONS.is_file():
            prediction_path = DEFAULT_PREDICTIONS
        if prediction_path:
            for name, row in read_points(prediction_path, prediction).items():
                if name not in test or any(
                    not math.isclose(a, b, rel_tol=0, abs_tol=1e-7)
                    for a, b in zip(row["observed"], test[name]["point"])
                ):
                    raise ValueError(f"{prediction_path}: stored GPS for {name!r} does not match the test manifest")
                test[name]["prediction"] = row["point"]
                test[name]["error"] = row["error"]
        if not train and not test:
            raise ValueError("No points found in the processed manifests")

        data = {"train": list(train.values()), "test": list(test.values())}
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
