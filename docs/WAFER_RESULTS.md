# WM-811K: measured results and evaluation notes

These results were produced by the included code on the real WM-811K download. They are project measurements, not published benchmark claims. The downloadable artifact reports contain the full-precision values, confusion matrices, sample predictions, and data provenance.

**Result sources:** [classical report](../artifacts/wafer_report.json), [CNN report](../artifacts/cnn_report.json), [classical split IDs](../artifacts/wafer_split.csv), and [CNN split IDs](../artifacts/cnn_split.csv). The original dataset is [WM-811K on Kaggle](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map).

## Dataset and cleaning

| Stage | Observations |
|---|---:|
| Original source rows | 811,457 |
| Labeled source rows | 172,950 |
| Unlabeled rows excluded from supervised learning | 638,507 |
| Invalid labeled maps excluded | 2 |
| Valid labeled maps converted to safe NPZ | 172,948 |
| Exact duplicate rows removed | 3,263 |
| Rows involved in label-conflicting duplicates removed | 28 |
| Final modeling observations | **169,657** |
| Manufacturing lots represented | **10,762** |

The two invalid maps had a dimension below the minimum supported size. Maps were resized to 40 × 40 using nearest-neighbor sampling to preserve the categorical encoding: 0 = outside the wafer, 1 = passing die, 2 = failing die. Unlabeled maps were excluded rather than treated as healthy.

Deduplication operates on the **processed 40 × 40 categorical maps**. For repeated maps with the same label, the first observation is retained. If identical processed maps have different labels, all observations for that map are removed. This also removes collisions introduced by resizing. No additional duplicates remained during the second, post-resize check. The recorded cleaning counts are in the classical report's `quality` and `dataset.metadata` sections.

The converter records the source's `trianTestLabel` metadata but this experiment uses a fresh lot-disjoint split. Its results therefore should not be compared directly to a paper that uses a different split or preprocessing protocol.

## Split and leakage prevention

| Partition | Observations | Lots |
|---|---:|---:|
| Training pool | 101,600 | 6,456 |
| Validation | 33,871 | 2,153 |
| Test | 34,186 | 2,153 |

There is **zero overlap in lot IDs** between partitions. Exact processed maps were deduplicated before splitting. Candidate group splits are balanced using label distribution alone, with seed 42; prediction scores are never used to choose a split.

The three classical models use all 101,600 training observations. Scaling and PCA are fitted on that training partition. Classical model selection uses **validation macro-F1**. Test metrics are computed only after the selected model has been fixed.

The CNN uses **18,000 training observations from the same 101,600-row training pool**. Its seeded training-only sample reserves up to 50 available observations per class and draws the remaining budget randomly. **All 33,871 validation and 34,186 test observations are retained.** Exact validation and test ID equality with the classical experiment was checked against the split CSV files. The unused training rows are explicitly labeled `train_unused` in the CNN membership file.

These models consequently share the same holdout data, but have different training budgets. Their scores describe the implemented experiments; they do not establish which architecture would win under equal training budgets or exhaustive tuning.

## Aggregate performance

Macro-F1 gives each of the nine classes equal weight. Balanced accuracy is the mean recall across the classes. Accuracy alone is insufficient here: **29,093 of the 34,186 holdout maps are `none`**, so an always-healthy classifier would reach approximately **85.10% accuracy** while detecting no defect class.

| Model | Input dimensions after reduction | Validation macro-F1 | Test accuracy | Test macro-F1 | Test balanced accuracy |
|---|---:|---:|---:|---:|---:|
| Random Forest / Spatial features | 37 | 0.714413 | 93.3248% | 0.715275 | 0.723467 |
| Logistic Regression / Spatial features | 37 | 0.606483 | 72.3308% | 0.594448 | 0.768059 |
| Logistic Regression / PCA 95% | 15 | 0.529501 | 55.8650% | 0.504604 | 0.708151 |
| Compact CNN | 2 × 40 × 40 input | 0.650226 | 79.3219% | 0.636501 | 0.736901 |

The selected classical model is the Random Forest. PCA reduced 37 engineered spatial descriptors to 15 components while retaining the configured 95% of training variance, but its logistic classifier performed worse on this task. Retaining variance is not the same as retaining the information needed to recognize rare defects.

The CNN ran 12 epochs on CPU. Epoch 9 achieved the highest validation macro-F1 and is the checkpoint used for the final test evaluation. The saved CNN training duration is approximately 208.84 seconds; this excludes data loading and preparation. The full epoch history is available in the CNN report.

## Per-class results and the important failure case

| Class | Test support | RF precision | RF recall | RF F1 | CNN recall | CNN F1 |
|---|---:|---:|---:|---:|---:|---:|
| none | 29,093 | 0.9667 | 0.9654 | 0.9660 | 0.7986 | 0.8815 |
| Center | 876 | 0.8382 | 0.8813 | 0.8592 | 0.9007 | 0.8101 |
| Donut | 124 | 0.8182 | 0.7984 | 0.8082 | 0.8790 | 0.7842 |
| Edge-Loc | 1,051 | 0.4887 | 0.6556 | 0.5599 | 0.5699 | 0.5021 |
| Edge-Ring | 1,897 | 0.9393 | 0.9294 | 0.9343 | 0.9341 | 0.9234 |
| Loc | 716 | 0.6180 | 0.4609 | 0.5280 | 0.5028 | 0.3538 |
| Random | 144 | 0.7485 | 0.8472 | 0.7948 | 0.9375 | 0.6294 |
| Scratch | 246 | 0.0896 | 0.0244 | 0.0383 | 0.3659 | 0.0385 |
| Near-full | 39 | 0.9487 | 0.9487 | 0.9487 | 0.7436 | 0.8056 |

**Scratch is a material weakness.** The selected Random Forest correctly identifies only **6 of 246 Scratch maps**, giving **2.44% recall**. Its 93.32% overall accuracy must therefore not be presented as evidence that all defect types are reliably detected. The CNN identifies 90 of 246 Scratch maps, raising recall to 36.59%, but its Scratch precision is only approximately 2.03%, so this improvement comes with many false alarms. Both Scratch F1 scores remain low.

Edge-Loc and Loc are also less reliable than Center, Donut, Edge-Ring, and Near-full in this evaluation. Near-full has just 39 test observations, so its apparently strong RF score rests on a small class-specific sample. These observations make the dashboard's per-class metrics and confusion matrix necessary parts of the project presentation.

Useful follow-up experiments include richer Scratch morphology descriptors, higher input resolution, more CNN training data, training-only resampling, and carefully bounded hyperparameter search. These are suggested future experiments; no unrun improvements are claimed here.

## What the explanations mean

The classical model exposes spatial feature importance, and the CNN exposes Grad-CAM over the actual categorical wafer map. The saved CNN report contains 18 held-out inspector examples with real 40 × 40 Grad-CAM arrays. They are generated from the selected epoch-9 checkpoint.

These explanations identify the map evidence used by a model. **They do not establish the physical root cause of a fabrication defect.** Confirming a process cause requires linked equipment, recipe, maintenance, and sensor records. The separate SECOM dataset does not identify the same wafers, so this project does not merge its sensor rows with WM-811K maps or claim a causal link between them.

The displayed class probabilities are uncalibrated model outputs. They should not be interpreted as validated operational risk probabilities.

## Reproduce the recorded experiment

Run from the project root after installing the project dependencies and obtaining the original WM-811K download. Read the data guide before converting the trusted source pickle.

```bash
python -m waferiq prepare-wm data/raw/wm811k/LSWMD.pkl --trusted-pickle --output data/processed/wm811k.npz
python -m waferiq train wafer --data data/processed/wm811k.npz --quick --seed 42
python -m waferiq train cnn --data data/processed/wm811k.npz --epochs 12 --batch-size 128 --learning-rate 0.001 --patience 5 --max-train-samples 18000 --seed 42
python -m waferiq export
```

The recorded classical run uses `--quick`: its Random Forest has 100 trees, maximum depth 16, minimum leaf size 2, and balanced bootstrap class weighting. The default non-quick configuration uses 240 trees and is a different experiment. Both logistic pipelines use C = 1.0, balanced class weights, and a maximum of 1,800 iterations; the PCA pipeline retains 95% of training variance.

The CNN uses two channels (valid-die mask and failed-die mask), three convolution blocks, coarse 3 × 3 spatial pooling, dropout, and a nine-class output. Rotation and reflection augmentation apply to training only. Cross-entropy uses weights derived from the selected training rows. AdamW starts at learning rate 0.001, and the learning-rate scheduler and checkpoint selection use validation data. There is no test-based early stopping.

Exact floating-point behavior and timings can vary with dependency versions and hardware. The reports record package versions, and the original artifacts preserve the measured run.

## Portable inference integrity

The static dashboard uses a JSON export of the same selected Random Forest. The exporter retains every tree split threshold and every leaf probability. Internal-node class vectors, which inference never reads, are represented as `null` to reduce asset size.

The resulting portable artifact is **18,242,853 bytes**, down from 32,387,038 bytes, without retraining or changing model scores. Its predictions were compared with the saved scikit-learn model for all **27** real inspector maps; the maximum probability difference was approximately **7.22 × 10⁻¹⁶**.

A browser implementation must first resize maps with nearest-neighbor indexing and reproduce the 37 spatial features. For Random Forest traversal, feature inputs must be cast with `Math.fround` before comparing against the original double-precision thresholds, matching scikit-learn's float32 tree inputs. Leaf values alone determine probabilities.
