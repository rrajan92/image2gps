# Handoff: k-NN lookup added to our Image2GPS model

*7 Dec 2026, branch `claude/improvements`. The final submission is due 8 Dec.*

## Status

| | |
|---|---|
| Ready to submit | **`runs/submission-v4/`** (`model.py`, `preprocess.py`, `model.pt` 161.5 MB): v3 plus a heading-aware lookup. Passes every local check. `runs/submission-v3/` (157 MB) is the fallback. |
| Leaderboard score | **[fill in after Jacob submits]**. The current best is 28.19 m. |
| Expected score | About 17–19 m for v4 (18–20 m for v3). |
| Code | On Jacob's laptop, branch `claude/improvements`. **Not committed or pushed yet.** |
| Large files | `runs/` and `data/.retrieval-features/` are git-ignored, so the bundles and feature cache are **not in git**. Ask Jacob to put them on the shared Drive if you need them. |

## What changed, in one minute

Our pipeline is unchanged. We added a **lookup branch** next to it (green in
[figures/lookup_branch_diagram.png](figures/lookup_branch_diagram.png)):

1. **Fingerprint.** For each photo, join the features the model already computes into one 2,560-number
   vector: CLS + 4 strips + GeM + ½ × the shared projection.
2. **Stored database.** The fingerprints and GPS of all 6,507 labelled images (1,636 photos + 4,871 video
   frames, train + validation), saved as buffers in `model.pt`. Video frames get a −0.03 similarity
   handicap, so a photo of the same spot wins when one exists.
3. **k-NN lookup.** Find the 10 stored fingerprints most similar to the test photo (cosine similarity) and
   take a similarity-weighted average of their GPS.
4. **Blend.** Final position = 80% lookup + 20% our regression, then the usual GPSFrame decode.
5. **Heading bonus (v4 only).** A small separate network predicts which way the photo faces. Each stored
   image's similarity gets + 0.03 × cos(gap between that predicted heading and the stored image's compass
   heading). Wrong matches usually face the wrong way: a median of 81° off, against 20° for right
   matches.

v3 trains nothing new. v4 adds one small network (2,304 → 512 → 36 direction bins, about 5 MB), trained on
cached features in seconds. The longer explanation, the papers and a report-ready paragraph are in
[EXPLAINER.md](EXPLAINER.md). All 40 experiments are in [EXPERIMENTS.md](EXPERIMENTS.md).

## Results

| Model | Validation, 584 photos (mean / median) | Simulated new spots (mean) | Class sample, 10 photos (mean) |
|---|---|---|---|
| Regression only (current config, retrained) | 27.1 / 18.7 m | 53.8 m | 41.6 m |
| Lookup only | 17.9 / 7.9 m | 53.5 m | 45.2 m |
| v3: 80% lookup + 20% regression | 17.6 / 8.8 m | 51.4 m | 40.6 m |
| **v4: v3 + heading bonus** | **16.2 / 8.7 m** | **50.8 m** | **38.5 m** |
| Iteration 1: plain DINOv2 lookup, photos only | 20.5 / 10.8 m | 68.4 m | 26.8 m |

- **v4 vs regression:** −10.9 m (95% CI −13.2 to −8.8 m). 440 photos better, 109 worse.
- **v4 vs v3:** −1.36 m (95% CI −2.32 to −0.40 m). Across three regression seeds: −1.36 / −1.35 /
  −0.69 m. Most of the gain is in the worst cases: P90 drops from 42.3 to 31.5 m.
- **Only a separate heading network works for this.** Using the model's existing heading head gains
  0.3 m, which isn't reliable. Retraining the joint model with a larger heading loss weight made things
  worse (EXPERIMENTS #44).
- **Simulated new spots:** we removed every training photo taken at the validation points, to mimic test
  photos from places we never photographed. v3 still beats regression there.
- **Speed (v4):** with the course evaluator, 120 images took 8.7 s to predict (73 ms each) and 52 s end
  to end. The limit is 7 min.
- **Watch the class sample.** 8 of its 10 photos are from one corner, and the lookup's top matches for
  that corner are 27–117 m away. It's only 3 places and was never used to choose anything, but it's the
  one warning sign.

## After the leaderboard score comes back

| Score | What to do |
|---|---|
| About 17–20 m | Done. Put the number in the report paragraph in EXPLAINER.md. |
| 22–28 m | The class-sample warning may be real. Try `runs/submission-final` (iteration 1) if we have a submission to spare. |
| Worse than 28.19 m | Go back to our current model. |

If v4 fails to run on the leaderboard for any technical reason, submit `runs/submission-v3`. It is the
same pipeline without the heading network.

Other bundles in `runs/`:
- `submission-final`: iteration 1, 105 MB.
- `submission-v2-photos`: same as v3 but with no video frames, 107 MB. Use it if an upload size limit
  bites. It is worse at new spots (68.6 m).
- `submission-regression-standin`: regression only.

## Important: the regression part is a stand-in

`runs/current/` (the real 28.19 m model) wasn't on Jacob's laptop. So the purple boxes in v3 use a
**retrain of the same config**: DINOv2-S gem-strips, soft 40 m zones, zone weight 0.25, heading weight
0.05, 20 epochs, seed 5190. It scores 27.1 m on validation, against the real model's ~28.6 m.

**To rebuild on the real checkpoint (Rahul?),** run these from the repo root with the CPU venv. For v4, add
`--heading-bonus 0.03` to both export commands; the exporter then trains the heading network itself.

```powershell
# 1. Feature cache for the database. Skip this step if Jacob shares data/.retrieval-features (~10 min CPU)
python -m scripts.extract_retrieval_features

# 2. Check on validation: build a database from train only, then score all 584 validation photos
python -m submission.export_retrieval --checkpoint <real checkpoint.pt> --k 10 --temperature 0.005 `
  --retrieval-weight 0.8 --geo-weight 0.5 --video-penalty 0.03 --database-splits train --output runs/v3-real-trainonly
python data/eval_project_a.py --model runs/v3-real-trainonly/model.py --preprocess runs/v3-real-trainonly/preprocess.py `
  --weights runs/v3-real-trainonly/model.pt --csv data/processed-session-holdout/validation_eval.csv

# 3. Final bundle: add the validation photos to the database, then verify it
python -m submission.export_retrieval --checkpoint <real checkpoint.pt> --k 10 --temperature 0.005 `
  --retrieval-weight 0.8 --geo-weight 0.5 --video-penalty 0.03 --database-splits train validation --output runs/v3-real
python -m submission.verify_retrieval --bundle runs/v3-real --checkpoint <real checkpoint.pt>
```

Step 2 should give about 17–18 m for v3, or about 16–17 m for v4. If it's clearly worse than the stand-in
(17.6 / 16.24 m), keep the stand-in bundle.

## Code changes

New files:
- `submission/export_retrieval.py`: builds a lookup bundle.
- `submission/retrieval_adapter.py`: the new `Model.predict`.
- `submission/verify_retrieval.py`: checks a bundle.
- `scripts/extract_retrieval_features.py`: the feature cache.
- `scripts/retrieval_*.py` and `scripts/paired_bootstrap.py`: the experiments.
- `scripts/heading_lookup.py` (the separate heading network and the heading bonus) and
  `scripts/heading_joint.py` (the multi-head comparison).
- `figures/lookup_branch_diagram.{png,svg}`: the diagram.

The exporter, adapter and verifier also gained an optional heading bonus (`--heading-bonus`,
`--heading-source dedicated|joint`). It's off by default: re-exporting v3 gives a byte-identical
`model.pt`.

Edited files (existing behaviour unchanged):
- `submission/export_submission.py`: `build_sources()` gained two optional arguments, `adapter` and
  `extra_constants`. The old export still passes `verify_submission.py`.
- `image2gps/features.py`: `embedding_subset_loaders` now accepts a validation fold whose images aren't
  in the training pool. Needed for the new-spots simulation.

## Gotchas

- **The course evaluator loads weights leniently** (`strict=False`) and silently skips tensors whose
  shape doesn't match. A broken bundle would run with an empty database. Always run
  `verify_retrieval.py`: it checks that every tensor loads (248 in v3, 256 in v4), and `predict` refuses to run if the database
  is empty.
- **Upload exactly three files.** Importing a bundle creates a `__pycache__` folder in it; don't upload
  that.
- `model.pt` is now 157 MB (v3) or 161.5 MB (v4), against the ~200 MB guideline.
- The test CSV's lat/lon (zeros) are never read. `verify_retrieval.py` checks that predictions are
  identical with the labels zeroed.

## Not done

- DINOv2-base features (idea 4 in the brief): no time.
- Re-ranking the top matches with patch-level features: skipped. It's complex, hard to fit in 200 MB,
  and recent papers report weak gains with plain DINOv2.
- A larger class sample or another check that the leaderboard photos come from places we photographed.
  Today's evidence: our leaderboard score (28.2 m) matches validation (28.6 m), not the new-spots
  simulation (~54 m).
