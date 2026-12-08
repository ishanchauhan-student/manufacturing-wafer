# ML methodology

## Research questions

1. How effectively do manufacturing sensor measurements identify pass/fail outcomes?
2. Does reducing the number of sensor dimensions improve or preserve validation performance while reducing model complexity or runtime?
3. Can engineered wafer spatial features and a compact CNN distinguish the available defect classes?
4. Which measurements or spatial patterns provide useful evidence for an engineer's investigation?

The unit of analysis differs between datasets. A SECOM row is a manufacturing observation with sensor measurements and a yield label. A WM-811K item is a wafer die-status map with its own spatial label and lot metadata. No identity mapping between the datasets is available, so combining their rows or presenting their predictions as matched evidence would be invalid.

## Sensor pipeline

The loader validates raw dimensions, allowed labels, timestamps, numeric values, and missingness. Labels become `0 = pass`, `1 = fail`. Anonymous measurements retain `sensor_000` through `sensor_589` identifiers.

Data are divided into training, validation, and test partitions before fitting preprocessing. The default stratified split keeps failure examples in each partition. A chronological alternative evaluates sensitivity to an ordered deployment scenario; report it separately because its class composition and difficulty can differ. SECOM does not provide usable production-lot identifiers, so a lot-disjoint sensor evaluation is not claimed.

Within each training fit, unusable or heavily missing columns are removed, remaining missing entries are imputed using training medians, and scaling statistics are learned from training data. The model then receives one of three representations:

| Representation | Interpretation |
| --- | --- |
| No dimensionality reduction | Every retained usable measurement |
| SelectKBest | Original measurements ranked using training labels |
| PCA | Linear combinations of standardized measurements capturing variance |

PCA's retained variance is not the fraction of failure information retained. A low-variance signal can still be valuable for predicting rare failures. This is why reduction is assessed using validation predictive metrics as well as feature count and time.

Logistic regression supplies a simple baseline. Random Forest models nonlinear relationships and interactions. XGBoost provides a gradient-boosted tree comparison and is included in the optional training dependencies (`requirements-training.txt`). The default Streamlit runtime evaluates the selected sensor model through its exported numerical representation without installing XGBoost. Comparisons use matching split identities. Optional hyperparameter search operates on training partitions; feature selection, imputation, scaling, PCA, and optional SMOTE stay inside the training pipeline. Validation and test rows are never oversampled.

Model choice uses validation average precision. The operating threshold is selected on validation predictions using an F2 objective that weights recall more strongly than precision. The saved holdout test evaluates the resulting selected decision rule. The dashboard's threshold curve is labeled with its evaluation partition. Exploring a threshold on test outcomes is a descriptive exercise, not a new unbiased benchmark.

## Wafer pipeline

WM-811K stores categorical die statuses, so interpolation must not create fractional class values. Prepared maps use nearest-neighbor resizing where normalization is needed. Classical features summarize defect density, radial and angular location, regional distribution, and map geometry. Their feature names stay available for explanations.

Supervised training retains labeled records. `none` is an actual labeled normal category; an empty or missing label is not relabeled as normal. The original lot identifiers are kept. Exact duplicate maps are handled before splitting, and real-data evaluation keeps manufacturing lots separate between training, validation, and test. This reduces optimism from repeated maps or related wafers appearing on both sides of an evaluation split. The saved reports record the exact preprocessing counts and chosen split.

Classical classifiers provide a fast CPU baseline. The optional CNN receives separate in-wafer and failed-die channels, uses class-weighted training, and stops according to validation performance. Any augmentation is applied only to training examples. The CNN's test data are held back from model and epoch selection. A smaller experiment budget or sample cap is explicitly recorded; results from a subset must not be reported as full-dataset results.

## Metrics and what they mean

| Metric | Use |
| --- | --- |
| Precision | Among alerts, how many failures were correctly identified? |
| Recall | Among actual failures, how many were detected? |
| F1 | Balance of precision and recall at the selected threshold |
| Average precision | Ranking quality across recall levels under class imbalance |
| ROC-AUC | Ranking of positive versus negative examples |
| Balanced accuracy | Average recall across classes |
| Macro-F1 | Equal-weighted class performance for the wafer task |
| Confusion matrix | Which classes or outcomes are confused? |
| Training/inference time | Measured computational cost in the current environment |

Accuracy alone can conceal a poor rare-defect detector. Average precision is reported as average precision, not silently conflated with a different trapezoidal PR-AUC calculation. The report's failure prevalence is a useful reference for interpreting a sensor ranking score. Per-class wafer metrics identify whether majority classes dominate aggregate accuracy.

One reproducible split is useful for a project demonstration, but it is not a precise uncertainty estimate. Claims of superiority need repeated or nested validation, confidence intervals, and preferably an external or later-time dataset. Hardware and sample size must accompany runtime comparisons.

## Explainability and root cause investigation

Global importance describes how a fitted model uses features; local explanations describe a particular prediction. SHAP, when available and computed for the selected model, is named explicitly in the report. Otherwise, the implemented local feature-perturbation explanation is labeled as such. An explanation method is never relabeled “SHAP” merely because it produces a bar chart.

A perturbation compares a prediction with the result after replacing one feature with a training reference value. These contributions are not generally additive, especially when features interact. Correlated measurements can share or substitute predictive information, and replacing one measurement may create an unrealistic combination. PCA component attributions refer to components; they must not be directly renamed as physical sensor causes.

SECOM's anonymized columns cannot be named “chamber temperature,” “pressure,” or “gas flow” without a separate process dictionary. Likewise, an edge-ring wafer pattern does not prove a polishing or etching fault. The dashboard should use explanations to propose an **investigation**, followed by process records, maintenance logs, controlled comparisons, or experiments with engineering review.

## Reproducibility and deployment limits

- The seed, split sizes, feature counts, fitted model identity, data mode, and metrics are saved with each report.
- Synthetic data are independently identified and remain educational demonstrations.
- Classifier scores are not asserted to be calibrated risk probabilities.
- Model artifacts are local trusted files; raw user-uploaded pickle is not accepted by the web API.
- The hosted static dashboard shows an exported experiment snapshot. The Python server performs local inference with the actual saved models.
- New manufacturing tools, recipes, time periods, and sensor drift can change the input distribution. Deployment would require process-specific validation and monitoring before operational decisions.

## Primary references

1. [UCI SECOM](https://archive.ics.uci.edu/dataset/179/secom).
2. [WM-811K source publication](https://doi.org/10.1109/TSM.2014.2364237) and [dataset distribution](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map).
3. [scikit-learn: Pipelines](https://scikit-learn.org/stable/modules/compose.html).
4. [scikit-learn: Common pitfalls and data leakage](https://scikit-learn.org/stable/common_pitfalls.html).
5. [scikit-learn: Model evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html).
6. [SHAP: Causal insights and predictive models](https://shap.readthedocs.io/en/latest/example_notebooks/overviews/Be%20careful%20when%20interpreting%20predictive%20models%20in%20search%20of%20causal%20insights.html).
