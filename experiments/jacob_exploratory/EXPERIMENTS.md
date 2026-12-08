# Experiments log (branch `claude/improvements`, 7 Dec 2026)

**Setup.** Validation = the fixed session holdout in `data/processed-session-holdout` (584 photos = 73
photo attempts × 8 directions, from the cloudy-evening A and sunny-afternoon B sessions, at 68 numbered
photo points). Training fold = 5,923 images (4,871 video frames + 1,052 photos). Every validation point
also has training photos from other sessions. Errors are Haversine metres on validation. Seed 5190
everywhere. Wall-clock times are on a 12-core Windows laptop CPU. "k-NN" means: cosine similarity between
L2-normalized frozen DINOv2-small features. The prediction is the softmax(similarity / T)-weighted mean
GPS of the top-k database images.

**Reference model.** `runs/current/` (the 28.19 m submission) was not available. So I retrained the same
config (DINOv2-S gem-strips, soft 40 m zones, zone weight 0.25, heading weight 0.05, 20 m interleaved
batches, square-root cell balancing, 20 epochs, seed 5190) on CPU as a stand-in: **27.14 m** validation
mean. That is close to the team's ~28.6 m.

| # | Change | Reason | Val mean | Val median | Val P90 | Wall-clock | Notes |
|---|---|---|---|---|---|---|---|
| 0 | Clean feature extraction (CLS, 4 strips, GeM) for train/val/test | Shared input for all retrieval runs. Same `ImageTransform` + `encode` as the trainer (bit-identical to the trainer's clean cached view) | – | – | – | 9.5 min (≈12 img/s) | `scripts/extract_retrieval_features.py` |
| 1 | Stand-in baseline: current config retrained | Reference for paired comparison and blending | 27.14 | 18.68 | 54.73 | 25 min feature cache + 1 min training | `runs/baseline-repro`, best epoch 18 |
| 2 | Pure k-NN, all 5,923 train images, CLS only | Brief idea 1: retrieval with no training | 32.67 | 11.88 | 92.19 | <1 s | best k=3, T=0.01 |
| 3 | … all images, CLS+GeM | Add GeM pooling | 29.78 | 10.73 | 88.36 | <1 s | k=2, T=0.01 |
| 4 | … all images, CLS+GeM+strips | Strips keep left-to-right layout | 25.04 | 8.99 | 67.53 | <1 s | k=2, T=0.005 |
| 5 | … video frames only | Are video frames useful neighbours? | 66.35 | 46.39 | 158.60 | <1 s | No. Video frames are 720×1280 from a different camera mode, with motion |
| 6 | **… 1,052 training photos only, CLS+GeM+strips, k=10, T=0.005** | Video frames crowd out same-point photos | **21.00** | **8.27** | **50.68** | <1 s | Best pure retrieval. A 18.9 / B 24.5. Flat for k = 5–30 |
| 7 | Split-half check of the 315-config sweep (#2–6) | Is picking on validation overfitted? | – | – | – | – | Tune on A → score on B: 24.5 (best possible on B 23.0). Tune on B → A: 34.2 (best 18.9). One session alone is a noisy selector. Using both sessions picks #6 |
| 8 | Point holdout: remove the query's own photo point from the photos database | Proxy for leaderboard photos at spots we never photographed | 43.02 | 23.82 | 113.83 | <1 s | **Retrieval's gain comes from revisiting known points** |
| 9 | Point holdout, all-images database | Do video frames rescue unseen points? | 43.72 | 22.34 | 124.25 | <1 s | Barely |
| 10 | Grid-subsampled database: 10 m cells, ≤1 / ≤2 / ≤5 per cell (130 / 257 / 630 images) | Test Austin's lightweight k-NN | 60.63 / 54.53 / 38.05 | 42.9 / 38.2 / 20.2 | 139.8 / 130.8 / 101.9 | <1 s | Confirms the hypothesis. Thinning throws away the near-duplicate views that make k-NN accurate |
| 11 | Neighbour-cluster averaging (keep only neighbours within r of the top-1; k 10–20, r 10–40 m) | Mode seeking (Vo et al. use KDE) | 21.77 (best) | 7.53 | 52.16 | <1 s | Lower median, higher mean. Not adopted |
| 12 | Normalize each strip separately | Equal weight per strip | 21.59 | 8.64 | 52.18 | <1 s | Not adopted |
| 13 | PCA whitening on training features (128/256/512 d) | Standard retrieval post-processing | 20.53 (512 d) | 8.26 | 56.19 | <1 s | Within noise of #6, worse P90. Not adopted |
| 14 | Top-1 similarity as a "known location" detector | Could a gate fall back to regression at unseen spots? | – | – | – | <1 s | No. Median top-1 cosine is 0.834 for known points vs 0.811 with the point removed: too much overlap |
| 15 | Regression retrained **without the 916 training photos at the 68 validation points** | Fair "new locations" (N) regime for regression | 53.84 | 40.06 | 120.77 | 1 min (cached features) | `runs/regression-new-locations`. Regression also leans on known points (27 → 54 m) |
| 16 | Retrieval in the N regime (database without any validation-point photo): photos / all images | Same regime for retrieval | 77.74 / 63.19 | 69.97 / 41.42 | 151.8 / 159.2 | <1 s | Worse than regression at truly new spots |
| 17 | Blend: w·retrieval + (1−w)·regression, w = 0…1, photos or all-images database, both regimes | Brief idea 2 | see table below | | | <1 s | `scripts/retrieval_fusion.py`, `runs/fusion/fusion.csv` |
| 18 | **Chosen: photos database, k=10, T=0.005, w=0.7** | Best K-regime region (w 0.6–0.9 all 20.2–21.0) | **20.47** | **10.80** | **48.58** | <1 s | A 19.2 / B 22.7. N regime 68.4 (vs 53.8 regression) |
| 19 | Hedge option: all-images database, w=0.3 | No loss at new locations | 24.43 | 15.83 | 53.28 | <1 s | N regime 53.9 (= regression) |
| 20 | Add 2 colour-jittered views of each photo to the database (from the trainer cache) | Lighting robustness | 20.35 (blend, k=30) | 10.88 | 48.02 | <1 s | +0.1 m for 3× database. Not adopted |
| 21 | Exported bundle of #18 (database = train photos), scored by the course `eval_project_a.py` on all 584 validation photos | End-to-end check | **20.472** | – | – | 58.6 s predict for 584 | Matches offline 20.47 to 1 mm |
| 22 | Final refit: database = train photos + 584 validation photos (1,636 photos) | Brief idea 3: more coverage, no re-tuning | not measurable (val is in the database) | | | | `runs/submission-final` |
| 23 | Seed check: regression retrained with training seeds 5191 / 5192, same blend (w=0.7) | Is the gain specific to one regression run? | 26.35 → 20.25 / 26.51 → 20.24 | – | – | 1 min each | Gain −6.1 / −6.3 m (CIs [−8.7, −3.6] / [−8.7, −3.9]). With seed 5190 (−6.7 m), the gain holds across 3 seeds. Submitted bundle uses seed 5190 |

Blend table (#17), mean / median / P90 in metres. K = normal validation (known points). N = all
validation-point photos removed from training and database (new points).

| database | w | K mean | K median | K P90 | N mean | N median | N P90 |
|---|---|---|---|---|---|---|---|
| – | 0.0 (regression) | 27.14 | 18.68 | 54.73 | 53.84 | 40.06 | 120.77 |
| photos | 0.3 | 23.40 | 15.65 | 50.60 | 58.53 | 47.26 | 127.01 |
| photos | 0.5 | 21.62 | 13.17 | 48.38 | 63.07 | 52.42 | 127.21 |
| photos | **0.7** | **20.47** | **10.80** | **48.58** | 68.35 | 59.42 | 134.43 |
| photos | 0.8 | 20.24 | 9.58 | 49.92 | 71.24 | 62.88 | 140.22 |
| photos | 1.0 (pure retrieval) | 21.00 | 8.27 | 50.68 | 77.74 | 69.97 | 151.83 |
| all | 0.3 | 24.43 | 15.83 | 53.28 | 53.87 | 39.72 | 123.86 |
| all | 0.6 | 23.41 | 12.36 | 62.21 | 56.25 | 38.61 | 137.54 |
| all | 1.0 | 25.30 | 9.27 | 67.95 | 63.19 | 41.42 | 159.19 |

**Paired comparison, final pick (#18) vs stand-in regression (#1), K regime, 584 images**
(`scripts/paired_bootstrap.py`, per-image errors in `runs/fusion/paired_blend.csv`):
- Mean 27.14 → 20.47 m (−6.67 m). 95% bootstrap CI over the 73 photo attempts: [−9.57, −3.94] m.
- 429 images better by >1 m, 126 worse by >1 m, 29 within 1 m. 55 of 73 attempts better on average.
- For comparison: pure retrieval (w=1) is −6.14 m [−10.14, −2.12] (404 better / 156 worse), and
  w=0.5 is −5.53 m [−7.56, −3.60] (437 better / 109 worse).

**Bug found and fixed during verification.** My first offline scripts averaged raw lat/lon (≈40°, −75°)
with float32 softmax weights. Weights that sum to 1 ± 1e-7 shift the mean by up to ~1 m. The exported
model averages in the local metre frame and was already correct. The scripts now use float64 weights.
All numbers above are from the corrected scripts. Offline and exported predictions now agree to 0.0001 m.

## Iteration 2 (building on the retrieval blend)

**Research (≈5 min, verified against the papers' abstracts and summaries):**
- Radenović, Tolias & Chum, TPAMI 2018: whitening learned from matching pairs beats PCA whitening; α-weighted query expansion.
- Vo, Jacobs & Hays, ICCV 2017: the best retrieval features came from networks trained with a geolocation (classification) loss.
- Arandjelović & Zisserman, CVPR 2012: database-side augmentation.
- Two-stage place recognition (retrieve, then re-rank with local/patch features: R2Former, PlaceFormer, EffoVPR): skipped.
  It needs padding-aware patch masks and a compressed token store to fit 200 MB, and recent papers report vanilla DINOv2
  re-ranking is often ineffective.

Scripts: `scripts/retrieval_iter2.py` (ideas 1–4), `scripts/retrieval_iter2_combo.py` (both regimes + split-half).
"Blend" below = w·retrieval + (1−w)·regression with the seed-5190 stand-in regression. K = known locations
(normal validation). N = new locations (all validation-point photos removed from training and database).

| # | Change | Reason | Val mean | Val median | Val P90 | Wall-clock | Notes |
|---|---|---|---|---|---|---|---|
| 24 | Learned whitening from 490 cross-session same-point, same-direction (±30°) training photo pairs; shrinkage 0.1/0.3/1.0, 128–1024 dims | Radenović et al.: learned whitening > PCA whitening | blend 20.27 at best (shrink 1.0, 1024 d) | 10.79 | 43.78 | <1 min for the grid | Weak shrinkage is much worse (24–27 m): 490 pairs can't estimate a 2,304-d covariance. Not adopted |
| 25 | **Geo-aware descriptor: DINOv2 descriptor + β × the regression model's 256-d hidden layer (`shared`)**, β = 0.25/0.5/1.0 | Vo et al.: geolocation-trained features retrieve better | retrieval 18.40 / **18.00** / 19.20; blend(0.7) 18.67 / **18.24** / 19.12 | 7.97 (β=0.5) | 40.39 | <1 s | Hidden layer alone: retrieval 23.24. The combination is what helps |
| 26 | α-weighted query expansion (n = 1, 2, 3, 5; α = 3) | Radenović et al. | blend 21.16 / 20.62 / 22.23 / 23.85 | – | – | <1 s | Not adopted |
| 27 | Database-side augmentation (n = 1, 2) | Arandjelović & Zisserman | blend 20.87 / 21.38 | – | – | <1 s | Not adopted |
| 28 | Spread-gated blend weight (high retrieval weight when the top-10 neighbours agree spatially) | Neighbour spread correlates 0.59 with retrieval error | in-sample best 17.28 (with #25) | 8.32 | 40.79 | <1 s | Split-half estimate 18.55 m, identical to the plain fixed blend's 18.55: the gain was selection optimism. Not adopted |
| 29 | **v2-photos: #25 (β=0.5) with photos database, w=0.8** | Flat optimum w 0.8–1.0 (17.6–18.0) | **17.71** | **8.82** | **40.49** | <1 s | A 16.45 / B 19.87. **N regime 68.60** (iteration 1: 68.35) |
| 30 | **v2-robust: #25 (β=0.5) with all images (photos + video frames), w=0.8** | With geo-aware descriptors, video frames help at new locations | **19.66** | 9.55 | 49.76 | <1 s | A 19.54 / B 19.87. **N regime 51.88, better than regression alone (53.84)** |
| 31 | Seed check of #29 vs iteration 1 (regression seeds 5190 / 5191 / 5192) | Does the hidden-layer gain depend on one training run? | 17.71 / 18.37 / 18.06 | – | – | 1 min | Gain over iteration 1: −2.76 [−4.06, −1.55] / −1.89 [−3.21, −0.58] / −2.18 [−3.63, −0.77] m. Robust |
| 32 | Errors by regression-error bin (0–10 / 10–25 / 25–50 / ≥50 m; n = 120/260/134/70) | Does v2 inherit regression's mistakes? | regression 6.5/16.8/34.5/86.9; iter1 12.7/12.3/23.7/58.0; v2-photos 9.9/10.6/20.1/52.8; v2-robust 9.6/10.9/24.2/61.0 | | | | v2-photos wins in every bin. v2-robust is slightly worse than iter1 when regression is badly wrong |
| 33 | Exported v2 bundles (database = train only), course `eval_project_a.py` on all 584 validation photos | End-to-end check | v2-photos **17.713**, v2-robust **19.658** | – | – | 38 s predict for 584 | Matches offline. Final refits (database + validation photos): `runs/submission-v2-photos` (107 MB), `runs/submission-v2-robust` (157 MB). 120 images: 7.7 s predict, ~44 s wall-clock |
| 34 | Course class sample (10 photos, 3 spots; pass/fail only, never for selection) | Sanity | iter1 26.8; v2-photos 38.0; v2-robust 40.9; regression 41.6 | | | | **Flag:** v2 is worse than iteration 1 here. Both pass. Too small to select on, see EXPLAINER |
| 35 | Simulated final refit: add one validation session's photos to the album, score the other session's queries | Is adding validation photos (whose hidden-layer features come from a model that never trained on them) safe? | iter1 A 19.16→18.23, B 22.71→22.72; v2-photos A 16.45→15.79, B 19.87→19.82; v2-robust A 19.54→19.08, B 19.87→20.11 | | | <1 s | Helps or neutral. Added photos are top-1 for only 8–16% of queries (no domination). Refit is safe |

**Paired comparison, recommended pick (#29 v2-photos), 584 validation photos, 95% bootstrap CIs over 73 attempts**
(`runs/fusion/paired_v2.csv`):
- vs stand-in regression (current config): 27.14 → 17.71 m, −9.43 m [−12.10, −6.94]. 430 images better / 117 worse
  (>1 m), 37 within 1 m. 62 of 73 attempts better.
- vs iteration-1 bundle: 20.47 → 17.71 m, −2.76 m [−4.10, −1.55]. 276 better / 132 worse, 176 within 1 m. 55 of 73 attempts better.
- v2-robust (#30) vs regression: −7.49 m [−10.01, −4.96], 412 better / 133 worse. vs iteration 1: −0.81 m
  [−2.62, +0.97], 252 better / 162 worse: a tie on known locations, but much better at new ones.

### Iteration 2b: one model for both regimes

| # | Change | Reason | Val mean (K) | Val median | Val P90 | New locations (N) mean | Notes |
|---|---|---|---|---|---|---|---|
| 36 | Album = photos + video frames, geo-aware descriptor, but subtract δ from the cosine similarity of video frames; δ = 0 / 0.01 / 0.02 / 0.03 / 0.05 / 0.08 / ∞ | Prefer a same-place photo when one exists, fall back on video frames when none does | 19.66 / 18.67 / 17.94 / 17.60 / 17.47 / 17.51 / 17.71 | – | – | 51.88 / 51.41 / 51.16 / 51.42 / 51.77 / 53.78 / 68.60 | Flat and near-best in both regimes for δ = 0.02–0.05 |
| 37 | **v3 = #36 with δ = 0.03 (middle of the flat range), w = 0.8, β = 0.5, k = 10, T = 0.005** | Removes the photos-vs-robust bet | **17.60** | **8.77** | **42.33** | **51.42** (median 29.44) | A 16.28 / B 19.85. Same as v2-photos at known spots, same as v2-robust at new ones |
| 38 | Seed check of v3 (regression seeds 5190 / 5191 / 5192) | Robustness | 17.60 / 18.24 / 17.63 | 8.77 / 8.62 / 8.91 | 42.33 / 43.09 / 42.44 | – | vs iteration 1: −2.87 [−4.36, −1.47] / −2.02 [−3.39, −0.66] / −2.61 [−4.13, −1.15]. vs v2-photos: −0.11 / −0.13 / −0.43 (CIs include 0) |
| 39 | Exported v3 (`runs/submission-v3`, album = train + validation, 6,507 entries, 157 MB) | Final bundle | see #40 | | | | `verify_retrieval.py`: PASS (248 tensors via course loader, offline parity 0.0002 m, hidden-label and batch checks). Class sample 40.6 m (same flag as #34) |
| 40 | Course `eval_project_a.py` on all 584 validation photos, v3 with album = train only (`runs/bundle-v3-trainonly`) | End-to-end check | **17.600** | – | – | – | Matches offline. 40 s predict for 584. Final bundle on 120 images: 7–8 s predict (~65 ms/image) |

**Paired comparison, final pick (#37 v3), 584 validation photos, 95% bootstrap CIs over 73 attempts**
(`runs/fusion/paired_v3.csv`):
- vs stand-in regression (current config): 27.14 → 17.60 m, **−9.54 m [−12.17, −7.16]**. 428 images better / 119 worse
  (>1 m), 37 within 1 m. 63 of 73 attempts better.
- vs iteration-1 bundle: 20.47 → 17.60 m, −2.87 m [−4.36, −1.47]. 278 better / 130 worse.
- vs v2-photos: −0.11 m [−0.89, +0.56]. Only ~50 images change by >1 m: a tie on known locations, while at new
  locations v3 is 17 m better (51.4 vs 68.6).

### Iteration 3: heading-aware lookup (analysis; not in the submitted v3 bundle)

Idea: wrong neighbours tend to face a different way. Among v3's top-10 neighbours, correct ones (<15 m) differ
from the query's true heading by a median of 20°, wrong ones (>50 m) by 81°. So add a heading-agreement bonus
to the lookup similarity: `similarity + λ · (ĥ_query · h_db)`. Here ĥ is a predicted (sin, cos) whose length is
the predictor's confidence, and h_db is the database image's recorded compass heading (all 6,507 have one).
Script: `scripts/heading_lookup.py`; table in `runs/fusion/heading_lookup.csv`. All other v3 settings unchanged.

| # | Change | Reason | Val mean (K) | Heading error (K) | New locations (N) mean | Notes |
|---|---|---|---|---|---|---|
| 41 | Bonus with the **true** query heading, λ = 0.005–0.1 | Upper bound (not usable at test time) | 17.60 → **15.29** (λ = 0.05) | 0° | 51.42 → 47.04 | Heading is worth up to −2.3 m (K) / −4.4 m (N) |
| 42 | Bonus with the existing heading head (trained as a 0.05-weight side task) | Uses what's already in `model.pt` | 17.29 (λ = 0.02) | median 27.5°, 67% within 45° | 50.70 | −0.31 m [−0.84, +0.21]. Split-half: λ picked on B makes A 0.75 m worse. Not reliable |
| 43 | **Dedicated heading predictor**: MLP (2,304 → 512 → 36 ten-degree bins, soft von Mises targets, photos weighted ×4, 60 epochs, AdamW) on cached training features. Chosen on an inner holdout of training photos (16 Nov morning A session: 20.4° median), never on validation | A better heading estimate | **16.24** (λ = 0.03); 16.44 / 16.26 at λ = 0.02 / 0.05 | median **19.0°**, 76% within 45° | 50.82 (λ = 0.03); best 50.66 (λ = 0.02) | K: **−1.36 m [95% CI −2.32, −0.40]**, 80 better / 52 worse (>1 m), ~60% of the oracle gain. Split-half: λ picked on A → B −1.56 m; picked on B → A −0.07 m. N: −0.6 to −0.8 m, CI includes 0. At new spots its heading error is 59.9° (worse than the existing head's 44.6°), but the bonus still doesn't hurt for λ ≤ 0.03 |

Takeaway: heading is a strong cue for rejecting wrong matches. A dedicated heading predictor makes it usable at
known spots (17.60 → 16.24 m). At unseen spots, heading prediction itself is unreliable and the bonus is
neutral to slightly helpful. The inner-holdout curve was still improving at 60 epochs. Not exported: it would
need the heading MLP (~1.2 M parameters, ~5 MB) and a 6,507 × 2 heading buffer in `model.pt`, plus re-verification.

| # | Change | Reason | Val mean (K), lookup blend at λ = 0 / best λ | Heading error (K) | Regression only (K) | New locations (N), λ = 0 / best | Notes |
|---|---|---|---|---|---|---|---|
| 44 | **Multi-head version**: retrain the joint GPS + heading model with heading loss weight 0.25 / 0.5 / 1.0 (current 0.05), then use that one model for the fingerprint, the 20% regression and the heading bonus. Script `scripts/heading_joint.py`, runs `runs/joint-heading-*`, table `runs/fusion/heading_joint.csv` | Could the existing multi-head model supply a good enough heading? | 0.25: 18.49 / 18.28; 0.5: 18.97 / 18.75; 1.0: 19.02 / 18.96 (v3: 17.60) | 28.1° / 27.8° / 26.5° (current 27.5°) | 27.67 / 26.75 / 27.82 (current 27.14) | 51.85 / 51.55; 52.16 / 52.16; 51.25 / 51.25 | **Worse.** A larger heading weight doesn't make the joint head's heading better (its input is the 256-d shared layer + a 128-d strip projection, a linear head), and it pulls the shared layer away from location, which weakens the fingerprint (+0.9 to +1.4 m before any bonus). The separate heading predictor (#43, 19.0°) is the one that works |

### v4: v3 + dedicated-heading bonus (λ = 0.03)

| # | Change | Reason | Val mean (K) | Val median | Val P90 | New locations (N) | Notes |
|---|---|---|---|---|---|---|---|
| 45 | Exported `runs/bundle-v4-trainonly` (database = train), course `eval_project_a.py` on all 584 validation photos | End-to-end check | **16.240** | 8.67 | 31.49 | 50.82 (offline, #43) | Matches offline exactly. A 15.43 / B 17.63. 44 s predict for 584 |
| 46 | Final bundle `runs/submission-v4` (database = train + validation, 6,507 entries; heading predictor trained on the training split only) | Final bundle | – | – | – | – | `verify_retrieval.py` PASS: 256 tensors via the course loader, batch sizes 1/4/32, hidden labels, offline parity 0.0000 m. model.pt 161.5 MB. 120 images: 8.7 s predict (73 ms/image), 52 s wall-clock. Class sample 38.49 m (v3 40.64, regression 41.6, iteration 1 26.8) |
| 47 | Seed check (regression seeds 5190 / 5191 / 5192; heading predictor fixed) | Robustness | 16.24 / 16.89 / 16.93 | 8.67 / 8.52 / 8.87 | 31.49 / 32.44 / 38.22 | – | vs v3: −1.36 [−2.32, −0.40] / −1.35 [−2.34, −0.46] / −0.69 [−1.63, +0.25] m |

Also re-exported v3 with the changed exporter: `model.pt` is byte-identical to `runs/submission-v3`.

**Paired comparison, v4 (#45), 584 validation photos, 95% bootstrap CIs over 73 attempts:**
- vs stand-in regression: 27.14 → 16.24 m, **−10.90 m [−13.22, −8.84]**. 440 images better / 109 worse (>1 m), 35 within 1 m.
  69 of 73 attempts better.
- vs v3: 17.60 → 16.24 m, −1.36 m [−2.32, −0.40]. 80 better / 52 worse, 452 within 1 m. 44 of 73 attempts better.
  The gain is mostly in large errors (P90 42.3 → 31.5 m).
- Share within 5 / 10 / 25 / 50 m: regression 6 / 21 / 65 / 88%; v3 25 / 54 / 85 / 92%; v4 26 / 55 / 87 / 94%.

## Evaluation: 5-fold leave-one-round-out cross-validation of v4 (`scripts/cv_rounds.py`)

**Setup.** One fold per photo round (11-10, 11-12, 11-14, 11-16, 11-19; 1,636 photos, 205 attempts). Every
video frame is always in training. Each fold retrains everything that saw labels on the other four rounds only:
the regression model (same config, fixed 20 epochs, final epoch kept, so the held-out round never picks a
checkpoint), v4's heading predictor, and the album. Three versions of each fold:
**K** known spots (other rounds' photos of the same points kept); **N** new point (photos at the held-out
points dropped; routes A and B interleave, so the other route's photos are still a median ~10 m away);
**F** video only nearby (every photo within 25 m of a held-out photo dropped; 0–271 photos survive).
Harness check: on the original split it reproduces `runs/baseline-repro` epoch by epoch, v3 17.600 m and
v4 16.240 m. Pooled means over 1,636 photos; 95% CIs resample whole attempts. Outputs: `runs/cv-rounds/`
(CSVs, per-image predictions, fold models), figures `figures/cv_*.png` (`scripts/cv_rounds_plots.py`).
Run time: ~12 min for the 15 regression retrains, ~11 min for the heading predictors, ~80 s for the analysis.

| | Regression | v3 | v4 | v4 − v3 | v4 − regression |
|---|---|---|---|---|---|
| K mean / median / P90 | 26.68 / 18.27 / 57.1 | 17.75 / 8.84 / 39.9 | **17.49** / 8.58 / 36.6 | −0.26 [−0.91, +0.37] | −9.19 [−10.69, −7.83] |
| N mean | 34.10 | 27.51 | **26.94** | −0.57 [−1.35, +0.12] | −7.16 [−8.78, −5.55] |
| F mean | **61.85** | 66.90 | 66.40 | −0.50 [−1.76, +0.74] | +4.55 [+2.14, +6.76] |
| K within 5 / 10 / 25 / 50 / 100 m | 6 / 22 / 66 / 88 / 96% | 26 / 55 / 84 / 92 / 97% | 27 / 56 / 84 / 93 / 97% | | |

Findings:
- **The single-split numbers hold up.** v4 is 17.49 m in cross-validation (17.75 m for v3) against 16.24 m (17.60 m for v3) on the single split. The gain over regression (−9.2 m) is stable on every round.
- **The heading bonus at λ = 0.03 does not replicate on untouched rounds.** It helps the three rounds used for tuning (11-14 −0.6, 11-16 −0.8, 11-19 −2.3 m) and hurts the two never used (11-10 +0.45, 11-12 +1.07 m). **λ = 0.01 helps every round**: −0.48 m vs v3 [−0.77, −0.20] at K, −0.50 [−0.89, −0.12] at N. That is a small but reliable gain. Against λ = 0.03 it is −0.22 [−0.69, +0.23]. The joint model's own heading head is as good as the dedicated predictor here (−0.02 m), and the true heading would give −1.5 m (K) / −3.1 m (N).
- **Tuning optimism (nested selection over a 10,800-setting joint grid):** at K, settings picked on 4 rounds and scored on the 5th give 17.11 m. Fixed v4 gives 17.49 m, the in-sample best 16.74 m. v4's settings are not overfitted (re-selecting would gain 0.4 m), and selection optimism is ~0.4 m.
- **Ablation at K** (Δ vs v4): plain average of the top 10 +9.1, thinned album +16.5, video-only album +28.1, no shared projection +1.4, CLS-only fingerprint +1.7, no video handicap +0.6, k = 1 +0.7, photos-only album ±0.0, no strips +0.1 (n.s.). The shared projection matters most at new points (+4.3).
- **Where the lookup stops helping:** with no photo within 25 m, regression alone (61.9 m) beats v4 (66.4 m), and the best blend weight drops to w = 0.1–0.2. The lookup's gain comes from photo coverage.
- Regression checkpoint selection on the held-out round would have flattered regression by up to 3.6 m (11-19 K: 27.8 → 24.2 m), which is why the folds keep the final epoch.
