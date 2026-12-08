# Main + v4: one SALAD encoder with v4's k-NN lookup

*8 Dec 2026, branch `claude/main-plus-v4` (from main at `9f9879a`). Diagram: https://claude.ai/artifact/N1aWczUycxyHUYGFnHcYYV*

## Result

| Model | Validation, 584 photos (mean / median) | 5-round CV, known spots | 5-round CV, new points | Class sample (10) | model.pt |
|---|---|---|---|---|---|
| Main as committed (SALAD dual reranker + gate), rebuilt here | 21.00 / 12.66 m | 20.04 m | 28.45 m | – | ~860 MB |
| v4 (`runs/submission-v4`) | 16.24 / 8.67 m | 17.49 m | 26.94 m | 38.5 m | 162 MB |
| **New (`runs/submission-v5-salad-knn`)** | **8.58 / 5.75 m** | **9.43 m** | **17.28 m** | **18.0 m** | **196 MB** |

- CV vs main: −10.6 m [95% CI −12.4, −8.9] at known spots and −11.2 m [−13.2, −9.3] at new points. It is better on all 5 rounds in both regimes.
- The validation number is the course `eval_project_a.py` on `runs/bundle-v5-salad-knn-trainonly` (gallery = training split).
- The submission bundle adds the 584 validation photos to the gallery.
- Timing: 120 images take 20 s of predicting and 46 s end to end on the laptop CPU.
- The bundle passed the course loader check (271/271 tensors), the zeroed-labels check and the batch-size check (1, 7 and 32 give identical output).

## Why main underperformed its own parts

SALAD retrieval alone scores 9.3 m on validation, but main's bundle scores 21.0 m. The cause is the gate. The SALAD export reuses the gate fitted for the old DINOv2-S prototype retrieval (31.5 m alone; radius 60 m, cap 1). That gate gives retrieval a mean weight of 0.40 and zero weight for 25% of photos. Most answers therefore stay close to the 27 m regression. v4's main lesson was that retrieval deserves a high fixed weight. With w = 0.8–1.0, main's own dual reranker drops to 9.3–10.8 m.

## What the new bundle does

- **Encoder:** one frozen SALAD encoder (DINOv2-B/14 + published SALAD weights), stored in float16.
- **Lookup (v4-style k-NN, over individual images rather than anchor prototypes):**
  - descriptor: PCA-512 SALAD descriptor
  - k = 10, softmax T = 0.01
  - −0.03 handicap for video frames
  - \+0.03 × heading agreement, from a dedicated heading net with 11.8° median error, against 27.5° and 20.7° for main's two heading heads
- **Regression:** main's SALAD heads, trained 20 epochs on the training split.
- **Blend:** fixed, 0.9 × lookup + 0.1 × regression.
- **Dropped:** DINOv2-S, the anchors and prototypes, both rerankers, the 4×4 patch grids and the gate.

## Settings, as chosen by the CV (`runs/main-plus-v4/cv_summary.json`)

| Setting | Choice | Why |
|---|---|---|
| Weight w | 0.9 | Pure lookup is 0.05 m better at known spots but 0.6 m worse at new points. |
| Heading bonus | 0.03 | 0.01 is equivalent (within 0.25 m in both regimes). |
| Video handicap | 0.03 | 0 or 0.1 change the result by under 0.3 m. |
| PCA width | 512 | Costs 0.2 m at known spots and 0.4 m at new points against 1,024, which would exceed 200 MB. |
| Temperature T | 0.01 | Beats 0.005. |

These settings were chosen from 30 variants on the same CV that scores them. Expect about 0.3–0.5 m of selection optimism; the gap to main is 20× larger.

## Caveats

- Main was rebuilt from its own code: `AnchorBank`, `train_heads`, `image2gps.retrieval`, the `run_retrieval_gate` calibration and main's default settings (5 candidates, T 0.035, heading 0.05, patch 1.6). Its DINOv2-S regression is my CPU retrain of the same config (27.1 m), because Rahul's runs aren't on disk. His checkpoint may move main by about a metre.
- The class sample is 18.0 m with the train + validation gallery and 15.9 m with the training-only gallery. That is 10 photos at 3 places, so this is noise-level, but worth knowing.
- The SALAD weights and source are third-party: `../third_party/` holds `dino_salad.ckpt`, `salad/` and `dinov2/`. They are needed only to rebuild, not to run the bundle.

## Reproduce

```sh
python -m experiments.main_plus_v4.cache_combined_features --checkpoint runs/baseline-repro/checkpoint.pt \
  --salad-weights ../third_party/dino_salad.ckpt --salad-source ../third_party/salad --dinov2-source ../third_party/dinov2
python -m experiments.main_plus_v4.main_plus_v4        # main rebuilt + v4 ablations on the validation split
python -m experiments.main_plus_v4.main_plus_v4_cv     # 5-round CV (uses the fold models in runs/cv-rounds/folds)
python -m experiments.main_plus_v4.export_salad_knn_submission --output runs/bundle-v5-salad-knn-trainonly
python -m experiments.main_plus_v4.export_salad_knn_submission --database-splits training validation --output runs/submission-v5-salad-knn
```
