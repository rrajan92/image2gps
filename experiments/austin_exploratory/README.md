\# Image2GPS — Exploratory Experiments



\## Overview



This directory preserves supplementary experiments conducted during development of the CIS 5190 Image2GPS final project.



The objective of these experiments was to investigate alternative localization methods and geographic post-processing techniques that could improve GPS prediction accuracy while maintaining low computational cost.



These experiments are maintained separately from the team's primary training, inference, and submission pipelines. Not all of the investigated methods were incorporated into the final team model.



\## Dataset and evaluation



The experiments primarily used the original session-based validation split:



\- 5,923 usable training images

\- 584 validation images

\- 368 cloudy-evening validation images

\- 216 sunny-afternoon validation images

\- 10 course-provided labeled test images



The course leaderboard evaluated submissions on a separate 120-image dataset.



Mean geographic distance error in meters was the primary evaluation metric. Median error, 90th-percentile error, standard deviation, and computational latency were also considered where applicable.



\## Experiment 1: Standalone k-Nearest Neighbors



\### Objective



Determine whether nearest-neighbor retrieval using frozen DINOv2 image embeddings could serve as an effective standalone GPS prediction method.



\### Method



Training image embeddings were extracted and L2-normalized. Nearest neighbors were retrieved using distance between normalized embeddings.



The following K values were evaluated:



1, 2, 3, 5, 10, 15, 25, 50, 75, and 100.



Both uniform and inverse-distance-weighted averaging were evaluated.



\### Results



The best standalone configuration was K=1, with a validation mean error of 26.816 m and median error of 8.525 m.



Increasing K generally degraded localization accuracy because averaging geographically separated but visually similar images introduced spatial ambiguity.



Although K=1 performed well on many images, it was also susceptible to substantial localization outliers. Consequently, standalone retrieval was not adopted as the sole prediction method.



\## Experiment 2: Geographic Projection



\### Objective



Investigate whether prior geographic knowledge could improve predictions without modifying or retraining the neural network.



\### Methods



Three geometric constraints were investigated:



\- Projection into the project boundary rectangle.

\- Projection toward the nearest mapped walkway centerline.

\- Projection into manually annotated walkable polygon regions.



Projection strengths of 25%, 50%, 75%, and 100% were evaluated.



The manually annotated map contained 26 walkable regions with 151 polygon edges. Predictions already located inside a valid polygon were left unchanged.



\### Results



| Model | No projection (m) | Best centerline projection (m) | Full polygon projection (m) |

|---|---:|---:|---:|

| GPS-only | 40.828 | 40.301 | 39.390 |

| Hard zone, 40 m | 27.257 | 26.909 | 26.789 |

| Soft zone, 40 m | 28.630 | 27.984 | 27.765 |

| Balanced soft zone, 40 m | 26.412 | Not evaluated | 25.514 |



Polygon projection generally outperformed centerline projection on local validation data. However, its benefits on the small labeled test set and the leaderboard were model-dependent.



Boundary projection provided relatively little benefit because most model predictions already fell within the project area.



The polygon editor, map geometry, and evaluation scripts are preserved for reproducibility.



\## Experiment 3: Confidence-Gated Projection



\### Objective



Determine whether selective projection could prevent harmful geometric corrections.



\### Method



Projection was conditioned on the soft-zone classifier's confidence, using top-1 probability, probability margins, and entropy-based confidence measures. Geographic correction distance thresholds were also investigated.



\### Results



| Method | Validation mean error (m) | 10-image test error (m) |

|---|---:|---:|

| No projection | 28.630 | 39.668 |

| Best middle-confidence gate | 28.101 | 36.602 |

| Full polygon projection | 27.765 | 33.564 |



Confidence gating increased the proportion of beneficial individual projections slightly, but it also prevented many beneficial corrections.



Both validation sessions independently favored full polygon projection over the tested confidence-gated alternatives.



The results suggest that zone-classification confidence is not necessarily a reliable measure of continuous localization accuracy or projection utility.



\## Experiment 4: Lightweight kNN Fusion



\### Objective



Investigate whether retrieval-based localization could supplement the learned GPS prediction head without the storage and computational costs of a full reference database.



\### Method



Existing frozen DINOv2 embeddings were reused for both the learned GPS prediction and nearest-neighbor retrieval.



Spatial reference databases were constructed using:



\- 10 m and 20 m geographic grid cells.

\- Maximum reference counts of four or eight images per occupied cell.

\- Representative embedding selection followed by visually diverse farthest-first selection.



Spatially sampled databases were compared with randomly sampled databases of equivalent size and the complete training reference database.



The experiment evaluated 164 configurations across different reference database sizes, neighbor counts, fusion weights, agreement gates, and polygon projection settings.



\### Selected lightweight configuration



\- Geographic cell size: 10 m

\- Maximum references per cell: 8

\- Total reference embeddings: 1,028

\- K: 3

\- Neighbor weighting: inverse distance

\- Conditional fusion weight: 0.5

\- Maximum weighted neighbor geographic spread: 20 m

\- Maximum disagreement with learned prediction: 60 m

\- Final geographic correction: full polygon projection



When both agreement conditions are satisfied, the learned and retrieval-based GPS estimates are averaged. Otherwise, the original learned prediction is retained. Polygon projection is subsequently applied.



\### Validation results



| Model | Reference count | Mean error (m) |

|---|---:|---:|

| Balanced soft zone | 0 | 26.412 |

| Balanced soft zone + polygons | 0 | 25.514 |

| Randomly sampled gated fusion + polygons | 1,028 | 25.115 |

| Spatially sampled gated fusion + polygons | 578 | 24.629 |

| Spatially sampled gated fusion + polygons | 1,028 | 23.414 |

| Full database gated fusion + polygons | 5,923 | 22.897 |



The selected lightweight configuration reduced the reference database size by 82.6%.



Before final submission, retrieval calculations were converted to float64 to improve numerical stability. The corrected lightweight model achieved a validation mean error of 23.415 m.



The original sweep results are retained separately from the precision-corrected implementation.



The selected configuration improved both validation sessions, although unrestricted cross-session hyperparameter selection did not consistently generalize.



\### Computational performance



A CPU component benchmark using actual cached embeddings measured the following median retrieval and fusion times before the final numerical precision correction:



| Reference database | Feature storage (MiB) | Retrieval and fusion (ms) |

|---:|---:|---:|

| 290 | 2.55 | 0.069 |

| 528 | 4.64 | 0.112 |

| 578 | 5.08 | 0.121 |

| 1,028 | 9.04 | 0.198 |

| 5,923 | 52.06 | 2.179 |



These are component-level measurements, not end-to-end inference times.



\## Selected Leaderboard Results



| Model | Mean error (m) | Inference time (ms/image) |

|---|---:|---:|

| Course baseline | 63.415 | 11.05 |

| GPS-only | 43.878 | 32.90 |

| Original soft zone + polygons | 37.057 | 31.83 |

| Balanced soft zone + polygons | 30.952 | 32.95 |

| Balanced soft zone + lightweight gated kNN + polygons | 29.045 | 34.26 |



Lightweight kNN fusion improved leaderboard localization accuracy by approximately 6.16% relative to the balanced soft-zone polygon model, with approximately 1.31 ms of additional average inference time.



These results document exploratory model configurations and do not necessarily represent the final or best-performing team submission.



\## Reproduction



Run experiments from the repository root using the project's Python environment.



The standalone kNN experiment requires the original frozen DINOv2 checkpoint and processed dataset. Geographic projection experiments require the saved model prediction CSVs and map geometry. Confidence gating additionally requires the original model bundle and compatible embeddings or images.



Lightweight fusion requires:



\- Training and validation feature arrays.

\- Corresponding feature index CSVs.

\- Cache metadata and provenance.

\- Saved balanced soft-zone validation predictions.

\- The annotated walkable polygon geometry.



Large dependencies, checkpoints, image datasets, cached embeddings, and per-image predictions are intentionally excluded from Git and must be obtained from the existing project artifacts.



Detailed commands and input requirements are provided in the experiment scripts and accompanying documentation.



\## Limitations



\- Hyperparameters were selected using the available validation sessions.

\- The two-session validation design provides limited evidence of generalization to unseen geographic locations and environmental conditions.

\- The 10-image labeled test set provides limited geographic coverage.

\- Polygon geometry is manually annotated and does not perfectly represent every physically accessible location.

\- Classifier confidence does not directly quantify continuous position uncertainty.

\- CPU component benchmarks depend on hardware, numerical precision, and threading configuration.



\## Conclusion



The exploratory experiments demonstrated that prior geographic knowledge and lightweight spatially balanced retrieval could improve existing learned localization models without retraining the image encoder.



The investigations also identified limitations of standalone nearest-neighbor retrieval, boundary-only projection, and confidence-based projection. These findings informed subsequent model development, including decisions not to incorporate certain methods into the final production model.

