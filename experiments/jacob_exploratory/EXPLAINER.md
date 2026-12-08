# What changed: geo-aware k-NN retrieval blended with our regression model

*For the Coordinate Descent team. Full log in `EXPERIMENTS.md` (40 experiments). All numbers are on our
session-holdout validation set (584 photos) unless stated.*

## TL;DR

- **New model (`runs/submission-v3`):** find the 10 labelled images that look most like the test photo
  and average their GPS (closer matches count more). Then blend: **80% that lookup + 20% our existing
  regression prediction.** Nothing new is trained. Three simple design choices make the lookup work:
  1. **What "looks like" means:** frozen DINOv2 features **plus our regression model's own 256-d
     hidden layer**, which already encodes campus geography.
  2. **What's in the album:** all our labelled phone photos and video frames.
  3. **Photos first:** a video frame must be clearly more similar than a photo (by 0.03 cosine) to be
     preferred.
- **Validation: 27.1 m → 17.6 m mean** (median 18.7 → 8.8 m, P90 54.7 → 42.3 m). 428 photos improve and
  119 get worse. The 95% bootstrap CI for the change is −12.2 to −7.2 m. The gain holds across three
  regression training seeds.
- **Also safe at spots we never photographed:** in that simulation it gets 51.4 m vs 53.8 m for the
  current model. The earlier bundles were 68 m there.

## v4 update: a heading-aware lookup (`runs/submission-v4`, recommended)

v4 is v3 plus one idea: **prefer matches that face the same way as the photo.** Among v3's top-10 matches,
correct ones (within 15 m) face a median of 20° away from the photo's true heading; wrong ones (more than
50 m off) face 81° away. So:

- A small separate network predicts which way the photo faces. It takes the same frozen features
  (2,304 → 512 → 36 ten-degree bins) and was trained in seconds on cached training features. Its settings
  were chosen on held-out *training* photos, never on validation. Median error: 19°.
- Each stored image's similarity gets + 0.03 × cos(gap between that prediction and the image's recorded
  compass heading). The prediction is a probability-weighted direction, so a less confident prediction
  has less effect.

| | v3 | v4 |
|---|---|---|
| Validation mean / median / P90 | 17.60 / 8.77 / 42.33 m | **16.24 / 8.67 / 31.49 m** |
| Simulated new spots | 51.42 m | 50.82 m |
| Class sample (10 photos) | 40.6 m | 38.5 m |
| vs v3 (95% CI) | – | −1.36 m [−2.32, −0.40]; across 3 seeds −1.36 / −1.35 / −0.69 m |

With the true heading, the same trick would reach 15.29 m, so the predictor captures about 60% of what
heading is worth. Two weaker alternatives:
- Our model's existing heading head (27.5° error) gains only 0.3 m, and that gain isn't reliable.
- Retraining the joint model with a 5–20× larger heading loss weight makes things *worse*. The shared
  layer that feeds the fingerprint starts serving heading instead of location.

Details: `EXPERIMENTS.md` #41–47, `scripts/heading_lookup.py`, `scripts/heading_joint.py`. The diagram in
`figures/lookup_branch_diagram.png` shows v4, including the heading predictor.

## What changed, in plain language

Before, a small network learned to map DINOv2 features to (east, north). Now we also keep an "album": a
descriptor and GPS label for each of our 6,507 labelled images (photos and video frames, training +
validation). At test time:

```
image ─► preprocess (unchanged) ─► frozen DINOv2-small ─► features [CLS | 4 strips | GeM]
                                                │
        ┌───────────────────────────────────────┴────────────────────────────────────┐
        ▼                                                                            ▼
 regression model (unchanged)                 descriptor = normalize([DINOv2 CLS, GeM, strips (each L2-normed),
   ├─ hidden layer (256-d) ────────────────►                        0.5 × regression hidden layer (L2-normed)])
   └─► position_reg                           similarity = cosine vs every album entry  (− 0.03 if the entry is a video frame)
                                              keep top 10; weights = softmax(similarity / 0.005) ─► position_ret
        └───────────────────────► final = 0.8·position_ret + 0.2·position_reg ◄──────────────┘
```

| Setting | Value | Why (validation) |
|---|---|---|
| Descriptor | DINOv2 CLS + GeM + 4 strips, + 0.5 × regression hidden layer | Pure retrieval: CLS 27.6 → +GeM 23.8 → +strips 21.0 → +hidden layer 18.0 m |
| Album | photos + video frames, video similarity −0.03 | Known spots 17.6 m (photos-only album: 17.7). New spots 51.4 m (photos-only: 68.6). Flat for penalties 0.02–0.05 |
| k, temperature | 10, 0.005 | Flat for k = 5–30. A low temperature means "trust the closest few" |
| Blend weight | 0.8 retrieval / 0.2 regression | Flat optimum: 0.8–1.0 all within 0.4 m |

Code: `submission/export_retrieval.py` builds the bundle. It reuses `export_submission.build_sources`, so
the DINOv2 port, heads, GPS frame and `preprocess.py` are the already-verified ones.
`submission/retrieval_adapter.py` is the new `predict`. The album is three fixed-shape buffers in the one
`model.pt`: descriptors, positions, video offsets.

## Why it should help (the ML idea)

This is **k-nearest-neighbour regression** in a good embedding space, the classic approach to image
geolocation:
- **Vo, Jacobs & Hays**, *Revisiting IM2GPS in the Deep Learning Era* (ICCV 2017), found nearest-neighbour
  retrieval over a geotagged database beat predicting a location class directly. They also found the best
  retrieval features came from a network **trained for geolocation**. That's why adding our regression
  model's hidden layer helps: generic DINOv2 features say "brick building with trees", while the hidden
  layer was trained to say "north end of Locust Walk".
- **Keetha et al.**, *AnyLoc* (2023): frozen DINOv2 features with GeM/VLAD-style aggregation are strong
  general place-recognition descriptors.
- **Radenović, Tolias & Chum** (TPAMI 2018): the GeM pooling we use.

A regression head must squeeze the whole campus into one smooth function, so it blurs nearby places
together (median 18.7 m). Retrieval can be as precise as the closest stored image (median 8.8 m), and
the 20% regression term pulls back occasional wrong matches.

**Why "photos first".** Our phone photos match test photos well (same camera, same framing), and video
frames are lower quality. With a photos-only album, retrieval is great where we took photos but
falls apart elsewhere. With everything weighted equally, the many video frames crowd out the right
photo. A small handicap on video frames gives both: a same-place photo wins when one exists; otherwise
the best video frames take over.

**What didn't help** (all in `EXPERIMENTS.md`):
- PCA whitening.
- Whitening learned from matching pairs (Radenović et al.): only 490 pairs for 2,304 dims.
- α-weighted query expansion and database-side augmentation.
- Neighbour-cluster averaging.
- Colour-jittered album copies.
- A blend weight that depends on how much the neighbours agree. It looked 0.4 m better, but a split-half
  check showed that was selection optimism.

**Austin's lightweight k-NN (hypothesis confirmed):** keeping only 1–2 images per 10 m cell raises
retrieval error from 21.0 m to 54.5–60.6 m. Dense, near-duplicate views are what make k-NN work. At our
scale the full album is cheap: 67 MB, and 120 queries is one matrix multiply.

## Before / after

| Model | Known spots: mean / median / P90 | New spots: mean |
|---|---|---|
| Current config (stand-in retrained, seed 5190) | 27.14 / 18.68 / 54.73 | 53.84 |
| Iteration 1: plain DINOv2 retrieval (photos), blend 0.7 | 20.47 / 10.80 / 48.58 | 68.35 |
| v2-photos: geo-aware retrieval (photos), blend 0.8 | 17.71 / 8.82 / 40.49 | 68.60 |
| v2-robust: geo-aware retrieval (photos + video, no penalty), blend 0.8 | 19.66 / 9.55 / 49.76 | 51.88 |
| **v3: geo-aware, photos + video with 0.03 video penalty, blend 0.8** | **17.60 / 8.77 / 42.33** | **51.42** |

"Known spots" is the normal validation set: every validation photo point also has training photos from
other sessions. "New spots" removes all 916 training photos taken at the 68 validation points, from the
regression model's training set (retrained) and from the album. It simulates leaderboard photos at spots
we never photographed.

The official `eval_project_a.py` on the exported v3 bundle (album = training data only) gives **17.600 m**
on all 584 validation photos, exactly the offline number. The submitted bundle also adds the 584
validation photos to the album (no re-tuning). A within-validation simulation of that refit (add one
session, score the other) helps or is neutral.

## What we're unsure about

1. **The course sample photos disagree.** On the 10 sample photos (3 distinct spots; pass/fail only, never
   used to choose anything):
   - iteration 1: 26.8 m
   - v3: 40.6 m
   - regression alone: 41.6 m

   A plausible mechanism is that v3's descriptor partly inherits the regression model's mistakes, and
   regression is bad at the 8-photo spot. On validation the effect is small: even on the 70 photos where
   regression is worst, the geo-aware retrieval beats iteration 1 (52.8 vs 58.0 m). I trust the 584-photo,
   3-seed evidence over 3 spots, but it's the main thing to watch.
2. **Do leaderboard photos revisit spots we photographed?** That mattered a lot for the earlier bundles,
   much less for v3, which is the best variant in both simulations. Evidence says mostly yes: the current
   model's leaderboard 28.2 m matches its known-spots validation (28.6 m), not ~54 m.
3. **Stand-in regression.** `runs/current/` wasn't on my machine, so the regression part and its hidden
   layer are my retrain of the same config (27.1 m vs the team's ~28.6 m). To use the real model, re-export
   from its training `checkpoint.pt` (command below) and re-check validation.
4. **Tuning on validation.** k, T, β, w and the video penalty were picked on the same 584 photos. All
   optima are flat and the gain holds across three seeds. Split-half selection suggests ~1 m optimism.

## CPU time, size, constraint checklist

- `predict` on 120 images: **7.9 s (66 ms/image)** via the course evaluator on my laptop. ~45 s end-to-end
  including decoding 120 full-resolution JPEGs. Retrieval adds ~nothing over one DINOv2 forward pass. The
  current model measured 33 ms/image on the leaderboard; expect about the same.
- `model.pt`: **157 MB** (DINOv2-S 88 MB, album 67 MB, heads ~2 MB).

| Constraint (writeup §2.2–2.7) | Status | How checked |
|---|---|---|
| Exactly `model.py`, `preprocess.py`, one `model.pt` | ✔ | `verify_retrieval.py` asserts the file list |
| Lookup table inside the one `Model`, saved in `model.pt` | ✔ | Album = buffers `retrieval_descriptors`, `retrieval_positions`, `retrieval_offsets`. The course's own lenient loader loads all 248 tensors (checked tensor by tensor). `predict` refuses to run if the album didn't load |
| `prepare_data` = one 224×224 input per CSV row, in order | ✔ | `preprocess.py` is the already-verified one, exact tensor match |
| Test lat/lon (zeros) never used | ✔ | Identical predictions with the CSV's GPS zeroed |
| No-arg `Model` / `get_model()`, `predict` → raw `[lat, lon]` | ✔ | Course evaluator runs it |
| Only torch / torchvision / numpy / pandas / Pillow; no transformers, timm, faiss, network | ✔ | Evaluator run with those imports blocked |
| CPU, < 7 min (~60 s CPU for 120 images) | ✔ | 7.9 s predict |
| `model.pt` < ~200 MB | ✔ | 157 MB |
| Batch-size independent; matches offline pipeline | ✔ | Batches 1/4/32 agree. Offline parity 0.0002 m |
| No leaderboard gaming | ✔ | Album holds only our own labelled images. No test labels, no filename lookups |

Reproduce (features: `python -m scripts.extract_retrieval_features`, 9.5 min CPU):
```
python -m submission.export_retrieval --checkpoint <regression checkpoint.pt> --k 10 --temperature 0.005 \
  --retrieval-weight 0.8 --geo-weight 0.5 --video-penalty 0.03 --database-splits train validation --output <dir>
python -m submission.verify_retrieval --bundle <dir> --checkpoint <regression checkpoint.pt>
python data/eval_project_a.py --model <dir>/model.py --preprocess <dir>/preprocess.py --weights <dir>/model.pt --csv data/class_sample/metadata.csv
```

## Report-ready paragraph (exploratory analysis)

> **Retrieval versus regression.** Because our frozen DINOv2 features already encode place identity, we
> tested k-nearest-neighbour (k-NN) geolocation (Vo et al., 2017; Keetha et al., 2023). Each query is
> matched by cosine similarity against our labelled images, and the prediction is the softmax-weighted mean
> GPS of the ten most similar images. With generic DINOv2 descriptors (CLS, GeM and horizontal strips) and
> a photo-only database, k-NN alone reduced mean validation error from 27.1 m (our regression model) to
> 21.0 m. Following Vo et al.'s finding that geolocation-trained features retrieve best, we appended our
> regression model's 256-dimensional hidden layer to the descriptor (18.0 m). We then blended 80% retrieval
> with 20% regression. Ablations show where the gain comes from. Thinning the database to at most two
> images per 10 m cell raised k-NN error to 54.5 m, so dense coverage is essential. When we removed all
> training photos taken at validation photo points, simulating unseen places, photo-only retrieval fell
> behind regression (68.6 vs 53.8 m). Adding our video frames to the database with a small similarity
> handicap (0.03), so a same-place photo is preferred when one exists, fixed this. The final model reaches
> 17.6 m at known places (median 18.7 → 8.8 m; 428 of 584 images improved; 95% attempt-level bootstrap CI
> for the change −12.2 to −7.2 m; consistent across three training seeds) and 51.4 m at unseen places,
> better than regression in both settings. Learned whitening, query expansion and confidence-gated
> blending did not help. On the leaderboard the model scored *[fill in]* m, against 28.2 m for regression
> alone.

| Model | Known places: mean / median | Unseen places: mean |
|---|---|---|
| Regression (current config) | 27.1 / 18.7 m | 53.8 m |
| k-NN, generic DINOv2 descriptor, photo database | 21.0 / 8.3 m | 77.7 m |
| k-NN, + regression hidden layer, photo database | 18.0 / 8.0 m | 74.3 m |
| Blend 0.8 k-NN + 0.2 regression, photo database | 17.7 / 8.8 m | 68.6 m |
| **Blend, photos + video (video handicap 0.03)** | **17.6 / 8.8 m** | **51.4 m** |
| k-NN on a thinned database (≤2 per 10 m cell) | 54.5 / 38.2 m | – |
