# Image2GPS geographic projection ablation

This is a standalone reproducible experiment. It contains saved prediction CSVs (not images or checkpoints) from the GPS-only, hard-zone 40 m and soft-zone 40 m runs, plus the existing map. No PyTorch, CUDA, retraining or embedding extraction is needed. Nothing here edits the model or submission files.

## Windows PowerShell, from the repository root

Extract the ZIP to a fresh folder under `runs`:

```powershell
Expand-Archive -LiteralPath "$HOME\Downloads\image2gps_projection_experiment.zip" -DestinationPath ".\runs\projection-experiment"
python -m pip install numpy matplotlib
python runs/projection-experiment/projection_ablation.py --output runs/projection-ablation-v1
```

Use the repository's activated .venv. The validation run reads all 584 predictions from each model, confirms matching IDs/coordinates, checks the reported raw error against the saved metrics, and evaluates 27 configurations. Use a fresh output directory each time. The script does not modify its inputs.

Once validation selection is frozen:

```powershell
python runs/projection-experiment/projection_ablation.py --split test --selection runs/projection-ablation-v1/selection.json --output runs/projection-ablation-v1-test
```

The second command evaluates the selected method from validation plus the unmodified prediction for each model on the 10 provided photos. It does not select or rank configurations using test data. The selected method, geometry, and validation inputs are checked before use.

## Methods

- None (control).
- Boundary projection at alpha 0.25, 0.50, 0.75, 1.00. Clip to the rectangle to get the target; move only outside predictions toward that target. Interior points are unchanged. Alpha below 1 does not guarantee feasibility.
- Walkway projection at alpha 0.25, 0.50, 0.75, 1.00. Find the closest point on the continuous mapped path segments; move the prediction by the given fraction of the displacement. Paths are clipped to the rectangle. Roads are displayed but are not candidates.

The coordinate calculations use a fixed local east/north meter frame, based on the center of the existing rectangle. Scoring uses great-circle distance, with the same Earth radius as the repository. The geometry and parameters are fixed independently of validation GPS labels. The rectangle is the repository's existing survey filtering bounds, not a separately verified official course boundary. The map labels pedestrian geometry only as `kind=path`, so not all real sidewalks are necessarily represented and eligible paths are not guaranteed to be walkable in reality. No map service is called at runtime.

## Files

- `inputs/campus.geojson`: snapshot of the repository map, based on OpenStreetMap contributors. See sources.json.
- `inputs/<model>/validation_predictions.csv`, `test_predictions.csv`, `metrics.json`: model run inputs. See sources.json for provenance.
- `projection_ablation.py`: standalone experiment code.
- `reference_results/`: results from the verification run on these exact inputs. Timing is machine-specific; the local run measures your laptop instead.

## Outputs

- `results.csv`: mean, median, population standard deviation, p90, percentages within 10 m/25 m, improved/worsened/unchanged percentages, error change, movement, counts outside the rectangle, and per-prediction CPU projection timing.
- `session_results.csv`: same accuracy metrics for each session.
- `selection.json`: winning configurations from validation only, with hashes of the exact script/geometry/validation inputs.
- `error_comparison.png`: mean and median comparison.
- `prediction_maps.png`: map showing measured positions, raw predictions, selected projected positions and displacement lines.
- `geometry.json`: fixed bounds, clipped path segments, audit counts and source hashes.
- `run_metadata.json`: input fingerprint and timing protocol.
- `<model>/predictions_<method>.csv`: every raw and projected prediction and paired error change.

Timing is warmed, batch-size-one CPU projection only: coordinate conversion, nearest-segment calculation, and interpolation. It excludes model inference, file loading, and scoring. The difference from the raw-copy control estimates extra projection cost, not total leaderboard inference time.

New runs can be assessed by adding a uniquely named folder to inputs with its validation/test prediction CSVs and optionally metrics.json, then using `--models name1 name2 ...`. The script checks the expected fixed fold (584 validation, 10 test), IDs, labels and recorded distances. Always write to a new output folder and select on validation before looking at test results.

For a future leaderboard bundle, only the chosen geometry and projection function need to be incorporated; no reference prediction CSV or ground truth should enter inference. No leaderboard submission or repository changes were made here.
