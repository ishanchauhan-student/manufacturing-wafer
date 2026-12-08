# Project explanation and demonstration guide

## Problem and solution

Semiconductor manufacturing produces many sensor measurements and spatial wafer test results. WaferIQ converts those inputs into an experiment dashboard with three linked questions: which observations are likely failures, which wafer patterns are present, and which inputs influenced the model's decision?

The sensor pipeline studies high-dimensional measurements with feature selection and PCA. The wafer pipeline studies die-status geometry. A shared dashboard makes the results easier to compare and investigate, while retaining the independent provenance of the two datasets.

## Suggested 5-slide presentation

| Slide | Content | Evidence to show |
| --- | --- | --- |
| 1. Problem and objective | Semiconductor yield, failure detection, interpretable investigation | Dashboard overview and separate dataset badges |
| 2. Data and preparation | SECOM sensor matrix, WM-811K maps, missingness, class imbalance | Data view and class distribution |
| 3. ML architecture | Train-only preprocessing, PCA/SelectKBest, classifiers, CNN | Pipeline view and dimension comparison |
| 4. Measured results | Validation selection, holdout metrics, confusion matrix | Current saved experiment metrics; include sample counts |
| 5. Use case and implementation | Engineer investigates an alert and reviews supporting evidence | Wafer inspection, sensor explanation, local prediction upload |

## A good live demonstration

1. Start `python -m waferiq serve` and open the dashboard.
2. Identify which displayed experiments use real data and how many samples they contain.
3. Compare the sensor models using average precision, recall, and the confusion matrix.
4. Show how PCA changes dimensionality and explain why retained variance does not guarantee better defect prediction.
5. Inspect one sensor alert. Explain the original sensor IDs and the actual explanation method named by the report.
6. Inspect a wafer map and its predicted defect class. Compare its ground truth and model score.
7. Review one imperfect prediction or minority class. Discuss what the error means operationally.
8. Show the Python CLI and explain how new training artifacts refresh the dashboard.

Do not type a guessed accuracy into a slide. Copy the final holdout values and dataset/split metadata from the saved experiment. If a short CNN run performs worse than a classical model, report that result and explain the experiment budget.

## Viva questions

### Why use two datasets?

They address complementary quality-control tasks. SECOM supports feature reduction and sensor-based failure prediction; WM-811K supports spatial pattern classification. They have no shared wafer identity, so they are analyzed independently.

### Why PCA and SelectKBest?

PCA compresses correlated measurements into components without using class labels. SelectKBest retains original measurements according to their association with training labels. Comparing them tests whether compactness, interpretability, and predictive performance trade off in this dataset.

### Why not report only accuracy?

Most observations may belong to the majority class. A classifier can obtain high accuracy while missing many failures. Recall, precision, average precision, macro-F1, and per-class confusion matrices expose that limitation.

### Is this actual root cause detection?

It ranks evidence for an investigation. Predictive explanations do not establish causal relationships. Confirming a cause requires process knowledge and additional evidence such as maintenance records, controlled interventions, or experiments.

### How is leakage avoided?

Splits are created before fitting transformations. Medians, scales, feature selection, PCA, and optional oversampling are learned from the training partitions. Validation selects models and operating thresholds. A separate test partition evaluates the final choice. Wafer splitting preserves manufacturing-lot separation and handles duplicate maps.

### What is the difference between a score and confidence?

The displayed score is the classifier's output for a class. A high score does not by itself guarantee that a stated percentage of similar production examples will be correct. Calibration and external validation are needed for that interpretation.

### What would be needed for a real factory deployment?

Mapped sensor definitions, relevant process history, representative new production data, calibrated thresholds based on operating costs, monitoring of drift and failure prevalence, and a review process with manufacturing engineers. This project provides a reproducible educational implementation and an investigation interface.
