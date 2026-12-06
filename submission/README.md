# Image2GPS leaderboard adapter

This directory is an independent submission tool for the course's three-file CPU
evaluation format. The training package, model heads, training loss, inference
preprocessing, and GPS conversion in `image2gps/` are preserved. No spatial
correction is enabled in this baseline.

## Set up in your clone (Windows PowerShell)

From the root of the cloned repository:

```powershell
git status --short --branch
git switch -c submission
```

If a local submission branch already exists, use `git switch submission`.
Extract the adapter ZIP into the repository root, so the new directory is
`image2gps/submission/` (next to the inner `image2gps/` package).
Use `git status --short` to check that only the new directory appears.

Use your existing working Python 3.12 environment, or create a separate CPU
environment for submission verification:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-dino.txt pandas
```

Below, `python` means that environment's Python. You can replace it with
`.\.venv\Scripts\python.exe` if you have not activated the environment.

## Export a checkpoint

Download Rahul's original `checkpoint.pt` and matching
`test_predictions.csv` from the shared project checkpoint folder:
https://drive.google.com/drive/folders/1uFSZRsEb-JwhD2fjNxze1sYC27W9-laG

Place them under `runs/rahul_baseline/` (already ignored by Git).
The exporter accepts any paths you specify. It creates a fresh output directory
and checks every parameter name and shape using strict loading before publishing
the bundle. It does not download pretrained weights.

```powershell
python -m submission.export_submission --checkpoint runs/rahul_baseline/checkpoint.pt --output runs/submission-baseline
```

Output files:
- `model.py`: standalone model and course entry points.
- `preprocess.py`: standalone CSV and image preprocessing.
- `model.pt`: a plain state dict with the original trained tensors.

The current submission expects PyTorch/torchvision, numpy/pandas for the course
evaluator, and Pillow (a torchvision dependency). Transformers is used only
when verifying against the original DINOv2 implementation on your computer.

## Verify locally

Download the instructor-provided sample photos and metadata (the folder named
`train`), plus `eval_project_a.py` from:
https://drive.google.com/drive/folders/1xo0Q1SnaX15VqLNL5hyMOs1BscNqIDjO

Put the ten sample photos and their original metadata.csv in
`data/class_sample/`. Put the untouched instructor evaluator at
`data/eval_project_a.py`.

Then run these two checks from the repository root:

```powershell
python -m submission.verify_submission --checkpoint runs/rahul_baseline/checkpoint.pt --bundle runs/submission-baseline --csv data/class_sample/metadata.csv --expected runs/rahul_baseline/test_predictions.csv
python data/eval_project_a.py --model runs/submission-baseline/model.py --preprocess runs/submission-baseline/preprocess.py --weights runs/submission-baseline/model.pt --csv data/class_sample/metadata.csv
```

The first command checks exact preprocessing, output count, zero-label
independence, strict weight loading, CPU prediction parity at multiple batch
sizes, and agreement with Rahul's saved predictions. The second runs the
instructor's actual local evaluator and reports the sample mean distance.
Only upload the three files emitted by the exporter after reviewing these results.

## Compatibility decisions

| Change | Reason | Scope |
|---|---|---|
| Export the training checkpoint's `model` dictionary as a plain state dict | The class evaluator loads matching tensor names from a state dict or a `state_dict` entry, not the original outer training checkpoint | Export only |
| Generate the course's no-argument `Model`, `get_model()`, and `predict(batch)` | The evaluator handles weight loading and requires raw latitude/longitude pairs | Submission only |
| Copy upstream `ImageTransform`, `GPSFrame`, and the model heads on each export | Maintain the same EXIF orientation, RGB, aspect-ratio padding, ImageNet normalization, pooling, origin and scale | Submission only |
| Substitute a PyTorch-only DINOv2 encoder in the generated copy | Course instructions list torch 2.9.1 but not Transformers; existing trained tensor names and values are retained | Submission only |
| Keep GPS origin and scale in generated source | The course specifies that normalization statistics belong in the submission model | Submission only |

The exporter currently supports the repository's ResNet-18 and ordinary
DINOv2-small models, including the existing pooling selections. It uses the
checkpoint's architecture and GPS metadata. A new trainable head, architecture
or preprocessing change may require an adapter update. Always use the training
code revision that produced the checkpoint and run the comparison against
the corresponding predictions before submitting. If the DINO constructor changes,
the exporter fails explicitly for review. It also rejects incompatible state
dicts. Rahul can keep training and exporting checkpoints with the existing code,
and should retain configuration, GPS frame, weights, source revision, and
corresponding prediction CSVs for each experiment.

## Verified baseline

Source revision: `8fe58fbb633095b8f521e0fdae3be41e7da52962`.
Checkpoint from `image2gps-dinov2-gem-strips-session-holdout`, epoch 16.
Tested on CPU with torch 2.9.1, torchvision 0.24.1, Transformers 4.57.1 for
reference inference only.

| Check | Result |
|---|---|
| Loaded tensors from the current checkpoint | 236, all matched |
| Class sample images transformed | 10; exact equality to upstream tensors |
| Hidden-label simulation | Same image tensors for all-zero GPS labels |
| Maximum difference versus original CPU prediction | 0.000000 m |
| Maximum difference versus saved prediction CSV | 0.000353 m |
| Rahul's saved mean error | 38.461881 m |
| Exported mean error (upstream distance function) | 38.461900 m |
| Official local course evaluator | 38.462 m, 10 examples |
| Course evaluator CPU inference time | 0.666 s, 66.607 ms/image |

The course evaluator was run outside the repository with Transformers import
deliberately blocked. The verifier also matched predictions at batch sizes 1,
4 and 32. The ResNet-18 export path passed a separate randomly initialized
checkpoint compatibility test; that test does not measure trained-model accuracy.
These checks are for the instructor's public example dataset. The leaderboard's
hidden-set score and runtime are still unmeasured.

No upstream files have been edited. No Git push or leaderboard submission has
been made.
