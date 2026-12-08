# SECOM sensor experiment: measured results

This document describes the bundled real-data run in `artifacts/sensor_report.json`. Every reported score below comes from that artifact. Synthetic demo scores and software smoke-test scores are excluded.

## Dataset and reproducibility

- Dataset: UCI SECOM, 1,567 production observations, 590 anonymous sensor columns, 104 failures and 1,463 passes.
- Overall failure prevalence: 6.6369%. Missing sensor cells: 4.5375%.
- Labels: original `-1` maps to pass / class 0; original `+1` maps to fail / class 1. Timestamps are metadata and are never classifier input.
- UCI catalog metadata lists 591 features; the downloaded `secom.data` numeric matrix actually contains 590 sensor columns, which this project validates.
- Main random seed: **42**. Train/validation subdivision uses seed 43. The diagnostic display sample uses seed 51.
- Report timestamp: `2026-12-08T15:07:25.655137+00:00`. This is the experiment execution time, not the date of the manufacturing observations.
- Dataset source: [UCI SECOM](https://archive.ics.uci.edu/dataset/179/secom); dataset citation: McCann, M. & Johnston, A. (2008), DOI [10.24432/C54305](https://doi.org/10.24432/C54305). Dataset license: CC BY 4.0.

### Exact partitions

| Partition | Observations | Failures | Passes |
|---|---:|---:|---:|
| Training | 939 | 62 | 877 |
| Validation | 314 | 21 | 293 |
| Test | 314 | 21 | 293 |

The nominal split is 60% / 20% / 20%; integer rounding produces the counts above. Each partition is stratified by the binary label. Exact zero-based row indices are saved under `split` in the report, so the partition can be audited.

### File fingerprints

| File | SHA-256 |
|---|---|
| `secom.data` | `20f0e7ee434f7dcbae0eea9ffff009a2b57f42d6b0dc9a5bd4f00782c0a3374c` |
| `secom_labels.data` | `126884cf453705c9e61a903fe906f0665a3b45ce3639e621edc5c93c89627e03` |

## Experiment protocol

1. Split the raw rows into training, validation and test partitions before fitting anything.
2. On training data, remove columns with more than 60% missing values and columns that have no variation. Fill remaining missing values with training medians and standardize using training means and standard deviations.
3. Compare three representations: all usable inputs; SelectKBest with training-label ANOVA F scores; PCA fitted on standardized training observations with a 95% explained-variance target.
4. Fit Logistic Regression, Random Forest and XGBoost for each representation, giving nine configurations. The bundled run uses fixed reproducible hyperparameters and class weighting. It does **not** use hyperparameter tuning or SMOTE.
5. Select the configuration with highest validation average precision (AP). For each configuration, choose a decision threshold maximizing validation F2. A threshold tie resolves toward the larger threshold.
6. Freeze the selected configuration and its threshold, then evaluate the held-out test partition. Other model configurations are also reported at their own validation-selected thresholds for comparison; their test results were not used to choose the deployed configuration.

Average precision is computed by `sklearn.metrics.average_precision_score`; it is not trapezoidal PR-AUC. F2 is `5 × precision × recall / (4 × precision + recall)`, making recall more influential than in F1. The same test prevalence is used when comparing AP across configurations.

Pipeline behavior follows the [scikit-learn Pipeline documentation](https://scikit-learn.org/stable/modules/compose.html), which explains why preprocessing should be fitted within training folds. [Average precision documentation](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html) defines the reported ranking metric.

## All measured model results

All values below are proportions, not percentages. “Dimensions” means the inputs reaching the classifier after the training-fitted transformations. Precision, recall and F1 use each row’s validation-selected threshold.

| Algorithm | Representation | Dimensions | Validation AP | Test AP | Test ROC-AUC | Test precision | Test recall | Test F1 | Threshold |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | None | 450 | 0.1164 | 0.1244 | 0.6164 | 0.0732 | 0.1429 | 0.0968 | 0.514778 |
| Logistic Regression | SelectKBest | 40 | 0.1410 | 0.1917 | 0.6215 | 0.1026 | 0.1905 | 0.1333 | 0.653939 |
| Logistic Regression | PCA | 154 | 0.1288 | 0.1324 | 0.5596 | 0.0688 | 0.7143 | 0.1255 | 0.002152 |
| Random Forest | None | 450 | 0.2003 | 0.2065 | 0.7348 | 0.1429 | 0.7619 | 0.2406 | 0.124208 |
| Random Forest | SelectKBest | 40 | 0.2011 | 0.1434 | 0.6925 | 0.1277 | 0.2857 | 0.1765 | 0.207844 |
| Random Forest | PCA | 154 | 0.1814 | 0.1695 | 0.5591 | 0.1000 | 0.5238 | 0.1679 | 0.121666 |
| XGBoost **(selected)** | None | 450 | 0.2328 | 0.1519 | 0.6483 | 0.1273 | 0.3333 | 0.1842 | 0.165080 |
| XGBoost | SelectKBest | 40 | 0.1946 | 0.1288 | 0.6464 | 0.1186 | 0.3333 | 0.1750 | 0.297975 |
| XGBoost | PCA | 154 | 0.1559 | 0.1980 | 0.6091 | 0.1167 | 0.3333 | 0.1728 | 0.202042 |

Random Forest without reduction has the highest test AP in this particular run. The published selection remains XGBoost without reduction because it won on validation AP. Switching to Random Forest after reading the test results would turn the test partition into another model-selection set; a new independent evaluation would then be needed.

## Selected model: XGBoost without dimensionality reduction

- Frozen alert threshold: **0.165080145001**.
- Validation AP: **0.232791**; validation F2 at the selected threshold: **0.374150**.
- Test AP: **0.151938**; test ROC-AUC: **0.648302**.
- Test precision: **12.7273%**; recall: **33.3333%**; F1: **0.184211**; F2: **0.251799**.
- Test balanced accuracy: **58.4755%**; ordinary accuracy: **80.2548%**.
- False-positive rate among actual passes: **16.3823%**.

### Confusion matrix

Rows are actual outcomes and columns are predicted outcomes.

| | Predicted pass | Predicted fail |
|---|---:|---:|
| Actual pass | 245 | 48 |
| Actual fail | 14 | 7 |

The model catches 7 of the 21 actual failures and misses 14. It raises 55 alerts, of which 48 are false alarms. These results establish a working, auditable ML experiment; they do not establish a factory-ready detector.

A classifier that always predicts pass would achieve 93.3121% test accuracy while detecting no failures. A constant-score ranking has AP equal to the test failure prevalence, 0.066879. This illustrates why the dashboard emphasizes AP, recall, precision and the confusion matrix instead of treating ordinary accuracy as the headline result.

## Dimensionality findings

- Training quality filtering: 590 raw columns → 450 usable columns; 140 removed.
- SelectKBest: 450 usable columns → 40 original sensor columns.
- PCA: 450 standardized usable columns → 154 components; cumulative retained training variance is 95.0380%.
- The two-dimensional scatter is a visualization of the first two training-fitted principal components; it is not a claim that two components retain 95% variance or that visible separation proves generalization.
- PCA preserves high-variance directions, not necessarily predictive directions. In this experiment the validation-selected model uses all usable columns. The project therefore demonstrates a real tradeoff instead of assuming dimensionality reduction always improves classification.

## Explanations and the meaning of root cause

The source sensor columns are anonymous. `sensor_103`, for example, is an index, not a documented temperature, pressure or equipment variable. The project cannot infer physical sensor names from these observations.

Two distinct methods are implemented:

- **Median-replacement sensitivity:** for a displayed observation, compute the original failure score, replace one candidate sensor with its training median, recompute the score and report the difference. Candidate sensors are ranked using training-fitted model information. Global importance is the mean absolute difference over up to 48 validation observations. These contributions are not additive and are explicitly not labeled SHAP.
- **SHAP:** the bundled selected XGBoost model has genuine TreeExplainer results for 12 displayed observations. Contributions and baseline are in **log-odds**; applying the logistic function to their total recovers the model probability score. The report also records the summed contribution of omitted features. For PCA models, SHAP values are labeled by principal component rather than misattributed to original sensors.

Top sensitivity candidates in this run:

| Sensor ID | Mean absolute score change |
|---|---:|
| `sensor_103` | 0.019336 |
| `sensor_477` | 0.016841 |
| `sensor_102` | 0.009069 |
| `sensor_031` | 0.007866 |
| `sensor_182` | 0.007189 |
| `sensor_202` | 0.005814 |
| `sensor_022` | 0.002951 |
| `sensor_319` | 0.002720 |
| `sensor_455` | 0.001851 |
| `sensor_338` | 0.001292 |

These are predictive associations. Replacing a single correlated sensor with a median can create an unrealistic combination of measurements; SHAP also explains model behavior rather than proving a process intervention. Physical root-cause confirmation needs process metadata, engineering investigation and controlled verification.

## Known limits

- The dataset contains only 104 failures, with 21 in the test set. Recall changes by about 4.76 percentage points when one additional test failure is detected. A single split should not be interpreted as a precise production performance guarantee.
- The run reports one seed. It does not include nested cross-validation uncertainty intervals, repeated experiments, an independent factory dataset, or prospective production testing.
- The default split is randomly stratified. It measures performance on held-out observations from the available dataset and does not simulate future production drift. A chronological split is available as an exploratory alternative.
- Sensor values come from an older dataset. No live production equipment is connected. Wafer-map data are a separate dataset and are never merged with SECOM rows as though they described the same wafers.
- The reported scores are uncalibrated classifier outputs. Class weighting and optional oversampling can change probability calibration; alert policy requires separate calibration and process-specific cost assessment.
- Threshold exploration in the dashboard uses validation data. Repeated manual optimization against test outcomes would invalidate the original holdout interpretation.
- Training and inference times are measurements from the development runtime. They are not controlled hardware benchmarks or guaranteed production latency.

## Software verification

- Python portable-model verification on 24 actual held-out rows: maximum absolute score difference **2.0337188e-07**.
- Independent Node.js audit of `dist/inference.js` on all 48 displayed real observations: maximum score difference **2.1475003575410767e-7**, **zero** thresholded prediction mismatches, maximum displayed explanation difference **1.7433941007505283e-7**.
- Sensor test suite: **10 tests plus 9 algorithm/reducer subtests passed**. Checks cover original label parsing, quoted timestamps, train-only preprocessing, split boundaries, JSON validity, input validation and prediction parity.
- Optional `tune=True, smote=True` branch was exercised separately on 800 deterministic synthetic observations using seed 47, three-fold GridSearchCV, all nine configurations and temporary outputs. It completed successfully, with zero portable-model error for its selected logistic model. These synthetic validation scores are not real SECOM performance results and did not replace the bundled artifacts.
- The optional SMOTE step is inside the imbalanced-learn pipeline, after train-fitted preprocessing/reduction. During GridSearchCV, each inner training fold fits its own filters, imputer, scaler, reducer and resampler. Inner validation, outer validation and test rows are never oversampled.

## Reproduce the bundled experiment

After installing the core and advanced dependencies and downloading SECOM:

```python
from pathlib import Path
from waferiq.sensors import train_sensor

report = train_sensor(
    data_dir=Path("data/raw/secom"),
    output_dir=Path("artifacts"),
    demo=False,
    seed=42,
    quick=False,
    split_strategy="stratified",
    include_xgboost=True,
    tune=False,
    smote=False,
    include_shap=True,
)
```

Use a different output directory for exploratory configurations so that the bundled run remains reviewable. Exact results may vary with dependency versions and hardware arithmetic; model and data fingerprints are recorded to make those differences traceable.

### Recorded package versions

| Package | Version |
|---|---|
| numpy | 2.3.5 |
| pandas | 2.2.3 |
| scipy | 1.17.0 |
| scikit-learn | 1.8.0 |
| joblib | 1.5.3 |
| xgboost | 3.4.1 |
| shap | 0.54.1 |
| imbalanced-learn | 0.14.2 |
