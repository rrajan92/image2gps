# image2gps dataset preparation

From the project root, run the exporter with Python 3.8+ and Swift on macOS. Swift is included in the Xcode Command Line Tools.

```sh
python3 scripts/prepare_dataset.py
```

The exporter reads SensorLogger recordings at `data/train/<recording>/` and the labeled photos listed in `data/test/metadata.csv`. It writes the images and manifests into `data/processed/`. For another export, pass a new directory with `--output`. Use `--fps` to change the default sampling rate of one frame per second.

## Alignment and heading

The exporter samples actual video presentation timestamps and uses the embedded SensorLogger capture timestamp for each sampled frame. When the timing track is absent, it uses the MP4 filename timestamp plus elapsed presentation time. `timestamp_source` records which method was used. The `timestamp_ns` column is capture time in epoch nanoseconds, and `video_pts_ns` is relative to the first video frame. [SensorLogger video timing reference](https://github.com/tszheichoi/awesome-sensor-logger/blob/main/VIDEO.md#aligning-video-with-sensor-data)

The current recording uses native iOS orientation values. The exporter interpolates the `Orientation.csv` quaternions, projects the rear camera’s forward axis onto the horizontal plane, and measures the clockwise bearing from true north. This assumes the recording used SensorLogger’s default north-aligned reference and the rear camera. Use `--camera front` for front-camera recordings. The exporter checks the recording metadata for the native iOS coordinate convention. [SensorLogger coordinate reference](https://github.com/tszheichoi/awesome-sensor-logger/blob/main/COORDINATES.md#orientation)

GPS coordinates are interpolated from `Location.csv` on the same clock. Frames require valid bracketing sensor samples or a sample at the exact timestamp. The defaults allow up to 3 seconds between GPS fixes and 0.25 seconds between orientation samples. Change these with `--max-gps-gap` and `--max-orientation-gap`. Near-vertical camera poses are skipped because their horizontal heading is poorly defined. The exporter reports skipped frames for each video.

## Model inputs and targets

| Manifest | Targets |
| --- | --- |
| `data/processed/train.csv` | `latitude, longitude` for the location head and `heading_sin, heading_cos` for the heading head. `heading_deg` is available for inspection. |
| `data/processed/test.csv` | `latitude, longitude` for location-only evaluation. |

Resolve the `image` column relative to the manifest directory and load image pixels as inputs. The test photos retain their original metadata. For a two-head model, evaluate only the location head on the test split. Decode a heading vector with `degrees(atan2(heading_sin, heading_cos)) % 360`. The `recording` column can be used for grouped validation once you have multiple recordings. Adjacent frames from a video are highly correlated.

## Train the PyTorch model

Use Python 3.12 for the pinned PyTorch and torchvision versions.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
TORCH_HOME="$PWD/data/.torch" .venv/bin/python -m image2gps.train
```

The first run downloads the ImageNet weights. Training defaults to 20 epochs on CUDA, Apple MPS, or CPU, depending on availability. The shared ResNet-18 backbone stays frozen by default. With more recordings, `--fine-tune` also trains its final block at one tenth the head learning rate. The dataset applies EXIF orientation, preserves the full image with aspect-ratio padding, and uses the backbone's ImageNet normalization. Training augmentation adjusts colors and brightness while preserving camera orientation. [Torchvision ResNet-18 weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)

The model predicts local east and north offsets. The origin and shared meter scale are fitted from the training fold alone, and the loss uses Smooth L1 on the scaled coordinates. The heading head learns the sine and cosine of true-north bearing with mean squared error. Validation reports geographic error in meters and shortest angular error in degrees.

With one recording, the final 20% of frames are held out for validation and the five seconds before the holdout are excluded from training. With multiple recordings, entire recordings are held out together. The checkpoint is selected using the combined validation loss. The original test split is evaluated with the location head after checkpoint selection.

The output directory defaults to `runs/image2gps/`. It contains `checkpoint.pt` with the learned weights and GPS transform, `metrics.json` with the training history and evaluation metrics, and `test_predictions.csv` with predicted latitude, longitude, and error in meters. Metrics include a baseline that predicts the training GPS origin for every photo. Use a fresh `--output` for another run.

```sh
.venv/bin/python -m image2gps.train \
  --evaluate runs/image2gps/checkpoint.pt \
  --output runs/location-eval
```
