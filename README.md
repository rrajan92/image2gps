# image2gps dataset preparation

From the project root, use Python 3.12 on Windows, macOS, or Linux.

```sh
python -m pip install -r requirements-processing.txt
python scripts/prepare_dataset.py --train-dir data/train --test-dir data/test --output data/processed
```

The exporter accepts the original SensorLogger MP4s and sensor files at `data/train/<recording>/`, labeled photo attempts at `data/train/<session>/<point-id>/attempt_*/`, or both. It reads test labels from `data/test/metadata.csv` and writes images, `train.csv`, and `test.csv`. PyAV decodes the original MP4s and reads their embedded capture timestamps. Use `--fps` to change the default sampling rate of one frame per second or `--motion-mask` to retain all native frames with validity flags. Use `--video-backend swift` on macOS for the original JPEG decoder. The two decoders can encode slightly different JPEG pixels. [PyAV time and timestamp documentation](https://pyav.org/docs/stable/api/time.html)

### Append new video recordings to the training fold

```sh
python3 scripts/prepare_dataset.py --append-videos-to data/processed-filtered \
  --motion-mask --output data/processed-filtered-videos
```

The append command processes new SensorLogger clips and reuses the images, labels, and test manifest from the supplied dataset. New recordings are marked `train_only=true`, so the grouped splitter keeps them in the training fold. A recording is treated as a whole group. For a dataset with a fixed split, the appended frames are assigned to training.

With `--motion-mask`, the exporter keeps every decoded native frame and writes `is_valid`, `invalid_reason`, and the motion measurements to the manifest. A frame is marked as moving when median GPS speed within 1.5 seconds on either side is at least 0.8 m/s, or when median 0.2-second gravity-direction change within 0.6 seconds on either side is at least 3°. The gravity signal remains useful where GPS speed is unavailable. The exporter also masks frames with unusable timing, GPS, or heading. Adjust the thresholds with `--motion-speed` and `--motion-tilt`. Training and the dataset map skip masked rows while the images remain available for review.

### Hold out one A and one B photo session

```sh
python3 scripts/holdout_photo_sessions.py --input data/processed-filtered-videos \
  --output data/processed-session-holdout \
  --validation-a 2026-11-14_cloudy-evening_A \
  --validation-b 2026-11-19_sunny-afternoon_B
```

Use `--data-dir data/processed-session-holdout` for the next training run. The `split` column in `train.csv` fixes the fold assignments independently of the seed and validation fraction. Both held-out photo sessions go to validation, and every video goes to training with its existing frame masks. Photo sites can recur across sessions, so this split measures performance on new captures at known locations.

### Share the raw sources and reproduce preprocessing

```sh
# Build the archive from the original captures.
python -m pip install -r requirements-processing.txt
python scripts/package_raw_dataset.py --output data/share/image2gps-raw.zip

# Extract and process it on Windows, macOS, or Linux.
python -m zipfile -e image2gps-raw.zip data/raw-share
python -m pip install Pillow
python scripts/reprocess_raw_dataset.py --raw-dir data/raw-share --output data/processed-custom
```

The raw archive contains the original MP4s, sensor CSVs, photo attempts, and location-only test data. It also includes a separate `frame-cache/` with every decoded video frame and its capture timestamp. The cache lets the receiving machine recompute labels and choose masks without Swift. It contains no GPS, heading, validity, or train/validation decisions.

When starting directly from the original `data/train` and `data/test` folders, run the same recipe with `--raw-dir data --video-backend pyav`. It decodes the original MP4s on the receiving machine. The recipe automatically uses a cache when present and no backend is specified.

The default recipe reproduces the session holdout used by the current checkpoint. It samples the original November 24 22:28:28 recording at 1 fps and filters that export together with the photo attempts. It then appends the seven newer clips at their native frame rates with motion masks, and holds out the cloudy-evening A and sunny-afternoon B photo sessions. Use `--bounds`, `--review`, or `--skip-filter` for the first filtering stage, `--motion-speed` and `--motion-tilt` for the newer clips, and `--validation-a` and `--validation-b` to change the held-out sessions. Use `--skip-motion-mask --fps 1` to sample the newer recordings without motion screening. This still requires valid GPS and orientation for each selected frame.

Run training, checkpoint evaluation, or the map renderer with `--data-dir data/processed-custom`. For a different pipeline, pass `--frame-cache data/raw-share/frame-cache` to `prepare_dataset.py` and run the individual filtering and splitting steps on its output.

### Share the already-processed fixed split

```sh
python3 scripts/package_dataset.py pack \
  --data-dir data/processed-session-holdout --output data/share/session-holdout
```

Share the two resulting ZIP64 archives. The training archive contains the usable training images and their CSV. The validation archive contains the held-out photos and their CSV, plus the separate location-only test split. The archives preserve the original JPEG bytes and relative paths. Masked frames are omitted from the archives.

With Python 3.12 available as `python`, extract both archives into the same directory and assemble the manifest:

```sh
python -m zipfile -e image2gps-train.zip data/shared
python -m zipfile -e image2gps-validation.zip data/shared
python scripts/package_dataset.py assemble --data-dir data/shared
```

Run training or checkpoint evaluation with `--data-dir data/shared`. Extraction and assembly use the Python standard library and can run on Windows without Swift.

## Alignment and heading

The exporter samples actual video presentation timestamps and uses the embedded SensorLogger capture timestamp for each sampled frame. When the timing track is absent, it uses the MP4 filename timestamp plus elapsed presentation time. `timestamp_source` records which method was used. The `timestamp_ns` column is capture time in epoch nanoseconds, and `video_pts_ns` is relative to the first video frame. [SensorLogger video timing reference](https://github.com/tszheichoi/awesome-sensor-logger/blob/main/VIDEO.md#aligning-video-with-sensor-data)

The current recording uses native iOS orientation values. The exporter interpolates the `Orientation.csv` quaternions, projects the rear camera’s forward axis onto the horizontal plane, and measures the clockwise bearing from true north. This assumes the recording used SensorLogger’s default north-aligned reference and the rear camera. Use `--camera front` for front-camera recordings. The exporter checks the recording metadata for the native iOS coordinate convention. [SensorLogger coordinate reference](https://github.com/tszheichoi/awesome-sensor-logger/blob/main/COORDINATES.md#orientation)

GPS coordinates are interpolated from `Location.csv` on the same clock. Frames require valid bracketing sensor samples or a sample at the exact timestamp. The defaults allow up to 3 seconds between GPS fixes and 0.25 seconds between orientation samples. Change these with `--max-gps-gap` and `--max-orientation-gap`. Near-vertical camera poses are skipped because their horizontal heading is poorly defined. The exporter reports skipped frames for each video.

### Photo attempts

For each attempt, the exporter matches JPEGs to `measurements.csv` by `image_basename`. It uses the supplied latitude, longitude, and `heading_true_deg`, and converts the timezone-aware photo, location, and heading timestamps to epoch nanoseconds. These timestamps retain the timing of each measurement. The supplied labels may precede the photo and use the location fix collected for the attempt.

Attempts without a CSV and rows without a matching image are reported and skipped. The photos are hard-linked on the same filesystem to avoid duplicating their storage, with copying used across filesystems. Photo-only export needs no video decoder.

## Model inputs and targets

| Manifest | Targets |
| --- | --- |
| `data/processed/train.csv` | `latitude, longitude` for the location head and `heading_sin, heading_cos` for the heading head. `heading_deg` is available for inspection. |
| `data/processed/test.csv` | `latitude, longitude` for location-only evaluation. |

Resolve the `image` column relative to the manifest directory and load image pixels as inputs. The test photos retain their original metadata. For a two-head model, evaluate only the location head on the test split. Decode a heading vector with `degrees(atan2(heading_sin, heading_cos)) % 360`. The `recording` field identifies the source capture, and `split_group` identifies the unit held together for validation.

## Train the PyTorch model

Use Python 3.12 for the pinned PyTorch and torchvision versions.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
TORCH_HOME="$PWD/data/.torch" .venv/bin/python -m image2gps.train \
  --data-dir data/processed-session-holdout
```

The first run downloads the ImageNet weights. Training defaults to 20 epochs on CUDA, Apple MPS, or CPU, depending on availability. The shared ResNet-18 backbone stays frozen by default. With more recordings, `--fine-tune` also trains its final stage at one tenth the head learning rate. Use `--fine-tune-layer3` to train the final two stages, with `layer3` at one hundredth the head learning rate. The backbone keeps its pretrained batch-normalization statistics in both modes. The dataset applies EXIF orientation, preserves the full image with aspect-ratio padding, and uses the backbone's ImageNet normalization. Training augmentation adjusts colors and brightness while preserving camera orientation. [Torchvision ResNet-18 weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)

The model predicts local east and north offsets. The origin and shared meter scale are fitted from the training fold alone, and the loss uses Smooth L1 on the scaled coordinates. The heading head learns the sine and cosine of true-north bearing with mean squared error. Validation reports geographic error in meters and shortest angular error in degrees.

For manifests without fixed assignments, validation holds out entire groups. A photo point ID groups every direction and repeat attempt across collection sessions, and each SensorLogger recording is its own group. With one eligible video recording, the default fallback holds out the final 20% of frames and excludes the five seconds before the holdout from training. The checkpoint is selected using the combined validation loss. The original test split is evaluated with the location head after checkpoint selection.

The output directory defaults to `runs/image2gps/`. It contains `checkpoint.pt` with the learned weights and GPS transform, `metrics.json` with the training history and evaluation metrics, and prediction CSVs for validation and test. The validation CSV includes measured and predicted headings and angular error. Both CSVs include predicted latitude, longitude, and location error in meters. Metrics include a baseline that predicts the training GPS origin for every photo. Use a fresh `--output` for another run.

```sh
.venv/bin/python -m image2gps.train \
  --evaluate runs/image2gps/checkpoint.pt \
  --output runs/location-eval
```

### Frozen DINOv2 experiment

```sh
.venv/bin/python -m pip install -r requirements-dino.txt
HF_HOME="$PWD/data/.huggingface" .venv/bin/python -m image2gps.train \
  --data-dir data/processed-filtered --backbone dinov2-small \
  --output runs/image2gps-filtered-dinov2
```

The DINOv2-S/14 encoder is frozen. Its global token feeds the shared projection and GPS head. The heading branch also uses patch features pooled separately in four image quadrants. The run trains 297,348 parameters across the shared projection and heads. It encodes one clean and two color-augmented views per training image and samples one cached view per epoch. Validation uses one clean view, and test inference uses the GPS head alone. Checkpoints include the encoder weights and configuration for local evaluation.

To compare pooling methods, add `--dino-pooling gem` or `--dino-pooling gem-strips` and use a new output directory for each run. Both options add a location-only GeM residual over the frozen patch features with a fixed exponent of 3. The residual starts at zero and adds 768 trainable weights. The `gem` mode keeps the 2×2 heading quadrants. The `gem-strips` mode averages over height into four ordered columns. Use `--dino-pooling gem-strips-spatial` to also feed those ordered strips into a separate zero-initialized GPS residual. This adds 3,072 trainable weights. New DINOv2 runs use contiguous patch grids for consistent average pooling on CPU and Apple MPS. Older checkpoints retain their original pooling path when reloaded. Heading results from older MPS runs use that earlier path.

### Heading supervision ablation

```sh
HF_HOME="$PWD/data/.huggingface" .venv/bin/python scripts/run_heading_ablation.py \
  --data-dir data/processed-session-holdout --output runs/heading-ablation
```

Both runs use the same initialization seed and frozen image embeddings. The trainer selects each checkpoint by mean validation GPS error, then evaluates it on the same test photos. The output contains separate `gps-only` and `gps-plus-heading` run directories. Use `--heading-weight 0` to train GPS-only as a standalone run.

Pass `--heading-weights 0 0.05 0.1 0.25 0.5 1.0` to sweep those weights. The experiment writes `summary.csv` with validation and test results for each run.

Add `--shared-residual` to test a 256-wide residual block between the shared projection and both DINOv2 heads. Its last layer starts at zero, so a matched shallow and residual run start with the same predictions.

The experiment stores train, validation, and test embeddings under `data/.dino-features/`. Use `--feature-cache-dir` to reuse them from a standalone DINOv2 run or pick a different cache location. Each cache entry is keyed by the images, encoder weights, pooling, and feature extraction settings. Labels are read from the current manifests when the cache is reused.

### Opposite-view GPS consistency

```sh
HF_HOME="$PWD/data/.huggingface" .venv/bin/python -m scripts.run_opposite_view_experiment \
  --workers 2 --output runs/opposite-view-experiment
```

The experiment compares GPS-only training, GPS-only training with paired batches, and paired training with a consistency penalty. It matches photos within the same attempt when their headings differ by at least 150° and their GPS labels are within 1 m. Paired batches still use every training image, including videos. The penalty applies Smooth L1 to the difference between the two predicted local offsets, with weight 0.25 by default. The summary reports GPS error and the separation between predicted GPS coordinates for all eligible held-out pairs.

### Grid zone and local GPS offset

Use `--zone-size-m 30` with the shallow DINOv2 GeM model to classify occupied local east/north cells. The offset head takes the visual features and all zone probabilities. During training it learns an offset from the labeled zone center. At inference it adds its bounded offset to the highest-probability zone center. The zone classification loss defaults to weight 0.25, and the heading head is trained normally.

```sh
HF_HOME="$PWD/data/.huggingface" .venv/bin/python -m scripts.run_zone_experiment \
  --output runs/zone-experiment --zone-sizes 25 30 40 --workers 2 \
  --reference-run runs/image2gps-dinov2-opposite-views/gps-only \
  --heading-reference-run runs/image2gps-dinov2-heading-weight-sweep/heading-0.05
```

Zone IDs and centers are derived from training labels. The summary reports held-out zone coverage, top-1 zone accuracy, GPS error, and the opposite-view gap. Checkpoint selection uses validation GPS error from the top-zone prediction.

Use `--zone-mode soft` with the trainer or the grid experiment to keep the continuous GPS head. The refiner receives the image features and all zone probabilities, and its correction starts at zero. Both training and inference use continuous coordinates. In the experiment, `--hard-zone-reference-run` adds a saved hard-zone model to the comparison.

### Soft 40 m zone loss ablation

```sh
HF_HOME="$PWD/data/.huggingface" .venv/bin/python -m scripts.run_zone_loss_ablation \
  --output runs/soft-zone-loss-ablation --workers 2 \
  --reference-run runs/image2gps-dinov2-zone-soft/zone-40m \
  --gps-reference-run runs/image2gps-dinov2-opposite-views/gps-only
```

The default sweep crosses heading weights `0`, `0.05`, `0.1`, `0.25`, `0.5`, and `1.0` with zone cross-entropy weights `0`, `0.1`, `0.25`, and `0.5`. A zone weight of zero disables zone label supervision. The GPS refiner still receives softmax outputs, which can learn through the GPS loss. The runner reuses the frozen DINOv2 feature cache and writes all results and both reference runs to `summary.csv`.

Add `--heading-gem --heading-weights 0.05 --zone-weights 0.25 0.5` to compare a heading head that uses shared CLS, horizontal strips, and GeM. It reuses the same cached embeddings. The test evaluator continues to request GPS predictions only.

Add `--batch-grid-size-m 20 --heading-weights 0.05 --zone-weights 0.25 0.5` to compare location-interleaved batches. The sampling grid is separate from the 40 m prediction grid. Every training image appears once per epoch, and the sampler works with the existing DINOv2 cache.

### Repeated video frame ablation

```sh
HF_HOME="$PWD/data/.huggingface" .venv/bin/python -m scripts.run_video_thinning \
  --output runs/video-thinning \
  --leaderboard-run runs/image2gps-dinov2-zone-soft/zone-40m \
  --interleaved-reference-run runs/image2gps-dinov2-soft-zone-location-batches/heading-0.05-zone-0.25
```

The ablation uses 20 m interleaving and samples up to ten video images per recording, 2 m cell, and 30° heading bin each epoch. The video timestamp identifies eligible frames. It changes the selected frames across epochs and keeps all still photos. The training split, GPS transform, 40 m prediction grid, and cached DINOv2 views are shared by all runs. Both arms train for 20 epochs, so the video cap reduces the number of optimizer steps. The summary reports mean, P50, and P90, and the density CSV uses the full training counts to label validation cells.

### Buffered geographic holdouts

```sh
HF_HOME="$PWD/data/.huggingface" .venv/bin/python -m scripts.run_geographic_holdouts \
  --output runs/geographic-holdouts \
  --leaderboard-run runs/image2gps-dinov2-zone-soft/zone-40m \
  --interleaved-run runs/image2gps-dinov2-soft-zone-location-batches/heading-0.05-zone-0.25
```

This compares shuffle and 20 m interleaving in three campus blocks while reserving the original session validation split as a separate reference. Each geographic fold holds out complete photo attempts and excludes training photos and video frames within 10 m of the block or any held-out photo. The frozen feature cache supplies clean embeddings for held-out images, and the GPS transform and zone grid are fitted only on the fold's training images. Both samplers use the full eligible fold with no video thinning. The output includes fold manifests, the split audit, and mean, P50, and P90 for each run.

To compare square-root cell balancing on the same splits, run the experiment again with `--balanced-against runs/geographic-holdouts` and a new output directory. The added arm uses `--batch-grid-size-m 20 --balance-location-cells`. It keeps the same number of draws per epoch, gives each cell draws proportional to the square root of its image count, and shuffles and cycles through each cell before repeating its images.

### Cell-weight exponent sweep

```sh
HF_HOME="$PWD/data/.huggingface" .venv/bin/python -m scripts.run_cell_weight_sweep \
  --output runs/cell-weight-sweep \
  --fold-dir runs/image2gps-dinov2-geographic-holdouts \
  --square-root-run-dir runs/image2gps-dinov2-sqrt-cell-balancing
```

`--location-balance-exponent` sets how strongly each cell's image count affects its draw quota. An exponent of 0 gives equal cell weights, and 0.5 reproduces `--balance-location-cells`. The sweep compares 0, 0.25, 0.5, and 0.75 on the same session split with three training seeds and fixed cached views. It selects the strongest alternative by average P90 over sparsely sampled validation cells, then compares that exponent with 0.5 on the buffered geographic holdouts at seed 5190.

### GPS correction capacity

```sh
HF_HOME="$PWD/data/.huggingface" .venv/bin/python -m scripts.run_refiner_capacity \
  --output runs/refiner-capacity \
  --baseline-summary runs/image2gps-dinov2-cell-weight-sweep/session_per_seed.csv
```

This compares the 128-wide baseline against correction heads with hidden widths of 64, 256, or two layers of 128. Use `--zone-refiner-widths 128 128` with the trainer for the two-layer head. All models use the same 40 m soft zones, square-root cell balancing, and frozen feature cache. The CSVs report mean, P50, and P90 across three seeds and by training density.

### Heading-aware retrieval

```sh
.venv/bin/python -m scripts.run_heading_retrieval \
  --checkpoint runs/image2gps-dinov2-sqrt-cell-balancing/session-sqrt-balanced/checkpoint.pt \
  --output runs/heading-retrieval
```

The diagnostic uses the clean cached CLS and GeM features to build directional prototypes from training images in 10 m anchors and eight compass bins. Visual similarity picks the same five anchors for each variant. The heading variants add a soft cosine agreement score. The blend uses the incumbent GPS prediction and gives retrieval more weight when the visual candidates agree spatially. Validation includes a true-heading diagnostic. Local test predictions use only the image and its model-predicted heading. The summary reports GPS mean, P50, and P90 by training density and the separation between opposite-facing predictions.

### Retrieval confidence after heading reranking

```sh
.venv/bin/python -m scripts.run_retrieval_gate \
  --checkpoint runs/image2gps-dinov2-sqrt-cell-balancing/session-sqrt-balanced/checkpoint.pt \
  --output runs/retrieval-gate
```

Compare blend confidence measured before and after heading reranking with the same retrieval predictions. The gate limits retrieval weight using the spatial spread among candidates. For each validation session, the calibrated gate selects the cutoff radius and weight cap using only other validation sessions. For local test it uses a fit from both validation sessions. The output includes the chosen settings, per-image retrieval weights, and performance on the incumbent's worst validation decile.

Export the final gate fitted on both sessions with `python -m scripts.export_retrieval_submission`. Pass the same `--checkpoint`, the experiment directory as `--gate-run`, and a new `--output`. The ZIP contains the standalone model and preprocessing files plus weights with the training prototypes embedded. The exported prediction CSVs use the final gate for both splits, so validation predictions differ from the cross-session evaluation.

For the image-shortlist variant, pass its experiment directory as `--gate-run` and the prototype-only submission directory as `--image-shortlist-against`. This embeds the training image descriptors as well as the prototypes. Individual images choose the candidate anchors, and heading-aware prototypes still score those anchors.

### Spatial GPS attention

```sh
HF_HOME="$PWD/data/.huggingface" .venv/bin/python -m scripts.run_spatial_attention \
  --output runs/spatial-attention \
  --baseline-summary runs/image2gps-dinov2-cell-weight-sweep/session_per_seed.csv
```

The experiment uses the three square-root-balanced checkpoints as starting points. It compares ten more epochs of the existing head at a learning rate of 0.0003 with an equally trained visual attention variant and a heading-conditioned variant. Both attention heads add a zero-initialized GPS correction over a 4×4 feature grid. The heading-conditioned query uses the predicted yaw, and the GPS loss does not backpropagate through that yaw. The attention variants share a separate feature cache, and the original pooled cache remains usable.

Use `--from-scratch` and a new output directory to train both attention variants from fresh heads for 20 epochs at a learning rate of 0.001. The reference is the original three-seed training run with the same schedule and frozen DINOv2 backbone.

### Predicted yaw as an input to GPS

```sh
HF_HOME="$PWD/data/.huggingface" .venv/bin/python -m scripts.run_yaw_conditioning \
  --workers 2 --output runs/yaw-conditioning
```

Both variants use the same GPS correction network, horizontal strips, and heading loss weight of 0.05. The control supplies two zero inputs to the correction head. The yaw-conditioned run fills them with the model's predicted unit heading vector during both training and inference. The GPS loss leaves the heading output detached from its gradients. Test evaluation requires only images and GPS labels.

For the shallow GPS model with yaw as the only new GPS input, use `--gps-correction yaw` with `--backbone dinov2-small --dino-pooling gem-strips --heading-weight 0.5`. The predicted yaw scales the 256 shared GPS features through a zero-initialized gain, and the GeM contribution follows the existing path.

To compare FiLM with direct yaw concatenation at the same heading weight, pass `--heading-weight 0.5 --corrections strips strips-yaw strips-film` to `scripts.run_yaw_conditioning`. FiLM uses predicted yaw to produce a per-channel gain and shift for the projected strip features. Both start at zero, so the conditioning starts as an identity transform. [FiLM paper](https://arxiv.org/abs/1709.07871)

To test FiLM on the GPS representation itself, pass `--corrections fusion fusion-film` and use `--reference-run` to include the best prior checkpoint on the same validation and test folds. This comparison uses the same learned fusion head for both runs. The FiLM variant modulates the concatenated CLS projection and GeM features before either contributes to GPS.

## View the dataset map

Generate the map and serve it at [localhost:8765](http://localhost:8765/).

```sh
python3 scripts/render_map.py --serve
```

Use **Test** or **Validation** under **Compare predictions** to switch the prediction overlay. Training, validation, and test locations have independent layer controls. Test predictions have dashed lines to measured GPS. For validation, select an image to see that pair's line and its measured and predicted headings.

The map uses `data/processed/` and the default run's prediction CSVs when available. To load the expanded run, pass its test CSV. The exporter picks up the validation CSV alongside it.

```sh
python3 scripts/render_map.py --predictions runs/image2gps-expanded/test_predictions.csv
```

For a checkpoint without a validation prediction CSV, export it with `--evaluate path/to/checkpoint.pt --validation --output runs/validation-export`. For older checkpoints, use the original manifest and split options. Use `--validation-predictions` to point the map to that CSV explicitly. Without `--serve`, the script writes a standalone `data/dataset-map.html` file. The included Penn campus basemap works offline. [OpenStreetMap contributors](https://www.openstreetmap.org/copyright)

## Filter training data

```sh
.venv/bin/python scripts/filter_dataset.py
```

The filter writes a separate `data/processed-filtered/` dataset with an `exclusions.csv` audit and a `filter_summary.json` summary. It checks geographic bounds, label validity, image decoding, blank frames, and exact file duplicates. Manual exclusions are recorded in `config/filter_exclusions.csv`. The default rectangle follows the main survey footprint with a GPS margin. To adjust it, pass `--bounds SOUTH WEST NORTH EAST` and choose a new `--output`. The original export remains available for reproducing earlier runs.

Use the filtered dataset for the next training run with `--data-dir data/processed-filtered`. The filter preserves all test rows and images. To review the retained and excluded locations on their own map, run the following command and open [localhost:8766](http://localhost:8766/).

```sh
python3 scripts/render_map.py --data-dir data/processed-filtered --output data/filtered-map.html --serve --port 8766
```
