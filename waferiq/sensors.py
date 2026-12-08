"""Leakage-safe sensor experiments and prediction for the UCI SECOM dataset.

All preprocessing is fitted inside the training pipeline. Model and alert-threshold
selection use validation data; test labels never influence either decision. The
explanations identify predictive associations, not manufacturing causes.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, fbeta_score, precision_recall_curve,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SECOM_SOURCE = "https://archive.ics.uci.edu/dataset/179/secom"
FEATURE_COUNT = 590
FEATURE_NAMES = [f"sensor_{i:03d}" for i in range(FEATURE_COUNT)]


def _numeric_array(X: Any, expected: int | None = None) -> np.ndarray:
    try:
        array = np.asarray(X, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("Sensor rows must contain numbers or null for missing values.") from exc
    if array.ndim != 2 or len(array) == 0:
        raise ValueError("Provide a non-empty two-dimensional array of sensor rows.")
    if expected is not None and array.shape[1] != expected:
        raise ValueError(f"Expected {expected} sensor columns; received {array.shape[1]}.")
    if np.isinf(array).any():
        raise ValueError("Infinite sensor measurements are not valid; use null for missing values.")
    return array


class SensorQualityFilter(TransformerMixin, BaseEstimator):
    """Remove unusable columns using only the observations supplied to fit."""

    def __init__(self, max_missing: float = 0.60):
        self.max_missing = max_missing

    def fit(self, X: Any, y: Any = None):
        X = _numeric_array(X)
        self.n_features_in_ = X.shape[1]
        self.missing_fraction_ = np.isnan(X).mean(axis=0)
        usable = self.missing_fraction_ <= self.max_missing
        self.constant_ = np.zeros(X.shape[1], dtype=bool)
        for column in np.flatnonzero(usable):
            finite = X[:, column][np.isfinite(X[:, column])]
            self.constant_[column] = finite.size < 2 or np.all(finite == finite[0])
        self.support_ = usable & ~self.constant_
        if not self.support_.any():
            raise ValueError("No variable sensor columns remain after training-data quality checks.")
        return self

    def transform(self, X: Any) -> np.ndarray:
        return _numeric_array(X, self.n_features_in_)[:, self.support_]

    def get_support(self) -> np.ndarray:
        return self.support_.copy()

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        names = np.asarray(input_features if input_features is not None else
                           [f"sensor_{i:03d}" for i in range(self.n_features_in_)])
        return names[self.support_]


class AdaptiveSelectKBest(TransformerMixin, BaseEstimator):
    """Select no more than k columns, including on small uploaded datasets."""

    def __init__(self, k: int = 40):
        self.k = k

    def fit(self, X: Any, y: Any):
        self.n_features_in_ = np.asarray(X).shape[1]
        self.selector_ = SelectKBest(f_classif, k=min(self.k, self.n_features_in_)).fit(X, y)
        return self

    def transform(self, X: Any) -> np.ndarray:
        return self.selector_.transform(X)

    def get_support(self) -> np.ndarray:
        return self.selector_.get_support()


class BalancedXGBoost(ClassifierMixin, BaseEstimator):
    """Compute the class ratio inside each fit, including inner CV fits."""

    def __init__(self, n_estimators=180, max_depth=3, learning_rate=0.045,
                 reg_lambda=6.0, seed=42, balance=True):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.reg_lambda = reg_lambda
        self.seed = seed
        self.balance = balance

    def fit(self, X, y):
        from xgboost import XGBClassifier
        positive = max(1, int(np.sum(np.asarray(y) == 1)))
        negative = int(np.sum(np.asarray(y) == 0))
        self.model_ = XGBClassifier(
            n_estimators=self.n_estimators, max_depth=self.max_depth,
            learning_rate=self.learning_rate, reg_lambda=self.reg_lambda,
            min_child_weight=3, subsample=0.9, colsample_bytree=0.8,
            scale_pos_weight=negative / positive if self.balance else 1.0,
            objective="binary:logistic", eval_metric="logloss", tree_method="hist",
            random_state=self.seed, n_jobs=1,
        ).fit(X, y)
        self.classes_ = self.model_.classes_
        self.n_features_in_ = self.model_.n_features_in_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.model_.predict(X)

    @property
    def feature_importances_(self):
        return self.model_.feature_importances_


def load_secom(data_dir: str | Path) -> dict[str, Any]:
    """Load original UCI text files. SECOM raw data contain 590 sensor columns."""
    root = Path(data_dir)
    features_path = root / "secom.data"
    labels_path = root / "secom_labels.data"
    if not features_path.exists() or not labels_path.exists():
        raise FileNotFoundError(
            f"Expected secom.data and secom_labels.data in {root}. "
            "Download SECOM first or explicitly choose demo mode."
        )
    X = pd.read_csv(features_path, sep=r"\s+", header=None, na_values="NaN").to_numpy(float)
    X = _numeric_array(X, FEATURE_COUNT)
    labels = pd.read_csv(labels_path, sep=r"\s+", header=None)
    if len(labels) != len(X) or labels.shape[1] not in (2, 3):
        raise ValueError("SECOM labels must contain one label, date and time for every sensor row.")
    raw_y = pd.to_numeric(labels.iloc[:, 0], errors="raise").to_numpy()
    if not np.isin(raw_y, [-1, 1]).all() or np.unique(raw_y).size != 2:
        raise ValueError("SECOM labels must include -1 (pass) and +1 (fail), with no other labels.")
    timestamp_text = labels.iloc[:, 1].astype(str)
    if labels.shape[1] == 3:
        timestamp_text = timestamp_text + " " + labels.iloc[:, 2].astype(str)
    timestamps = pd.to_datetime(timestamp_text.str.strip('"'), dayfirst=True, errors="raise")
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
              for path in [features_path, labels_path]}
    y = (raw_y == 1).astype(np.int64)
    return {
        "X": X, "y": y, "timestamps": np.asarray(timestamps, dtype="datetime64[ns]"),
        "feature_names": FEATURE_NAMES.copy(),
        "dataset": {
            "id": "secom", "name": "SECOM", "mode": "real", "samples": len(X),
            "features": X.shape[1], "positive_count": int(y.sum()),
            "negative_count": int((y == 0).sum()), "missing_rate": float(np.isnan(X).mean()),
            "source": SECOM_SOURCE, "doi": "10.24432/C54305", "license": "CC BY 4.0",
            "sha256": hashes,
            "note": "590 anonymous sensor columns in the raw matrix; UCI's catalog lists 591 features. No sensor-to-process dictionary is supplied.",
        },
    }


def generate_demo_data(n_samples: int = 1200, n_features: int = FEATURE_COUNT,
                       seed: int = 42) -> dict[str, Any]:
    """Reproducible synthetic data for interface development, never labeled SECOM results."""
    if n_samples < 120 or n_features < 40:
        raise ValueError("Demo generation requires at least 120 rows and 40 features.")
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=(n_samples, 14))
    loadings = rng.normal(size=(14, n_features))
    loadings *= rng.binomial(1, 0.25, size=loadings.shape)
    scales = rng.lognormal(mean=0.8, sigma=1.1, size=n_features)
    centers = rng.uniform(-30, 220, size=n_features)
    X = (latent @ loadings + rng.normal(0, 0.55, (n_samples, n_features))) * scales + centers
    risk = expit(1.7 * latent[:, 0] - 1.2 * latent[:, 1] + 0.8 * latent[:, 3]
                 + 0.6 * latent[:, 0] * latent[:, 2] - 3.9)
    y = rng.binomial(1, risk).astype(np.int64)
    if np.sum(y) < 12:
        y[np.argsort(risk)[-12:]] = 1
    missing_rates = rng.uniform(0.005, 0.12, size=n_features)
    X[rng.random(X.shape) < missing_rates] = np.nan
    n_dead = max(2, n_features // 35)
    X[:, -n_dead:] = np.nan
    X[:, -(2 * n_dead):-n_dead] = 7.0
    timestamps = np.datetime64("2026-01-01T00:00:00") + np.arange(n_samples) * np.timedelta64(10, "m")
    names = [f"sensor_{i:03d}" for i in range(n_features)]
    return {
        "X": X, "y": y, "timestamps": timestamps, "feature_names": names,
        "dataset": {
            "id": "secom-demo", "name": "Synthetic sensor demo", "mode": "synthetic",
            "samples": n_samples, "features": n_features, "positive_count": int(y.sum()),
            "negative_count": int((y == 0).sum()), "missing_rate": float(np.isnan(X).mean()),
            "source": "Deterministic local generator; not UCI SECOM observations.",
            "seed": seed, "note": "Synthetic evaluation demonstrates software behavior only.",
        },
    }


def _split_indices(y, timestamps, seed, strategy):
    ids = np.arange(len(y))
    if strategy == "stratified":
        development, test = train_test_split(ids, test_size=0.20, stratify=y, random_state=seed)
        train, validation = train_test_split(development, test_size=0.25,
                                             stratify=y[development], random_state=seed + 1)
    elif strategy == "chronological":
        order = np.argsort(timestamps, kind="stable")
        train_stop, val_stop = int(len(y) * 0.60), int(len(y) * 0.80)
        train, validation, test = order[:train_stop], order[train_stop:val_stop], order[val_stop:]
    else:
        raise ValueError("split_strategy must be 'stratified' or 'chronological'.")
    for name, subset in [("train", train), ("validation", validation), ("test", test)]:
        if np.unique(y[subset]).size != 2:
            raise ValueError(f"The {name} partition has only one class; use a different split or more data.")
    return train, validation, test


def _build_pipeline(algorithm, reduction, seed, quick, smote):
    reducer: Any = "passthrough"
    if reduction == "SelectKBest":
        reducer = AdaptiveSelectKBest(k=40)
    elif reduction == "PCA":
        reducer = PCA(n_components=0.95, svd_solver="full")
    if algorithm == "Logistic Regression":
        classifier = LogisticRegression(C=0.15, max_iter=2000, solver="lbfgs",
                                        class_weight=None if smote else "balanced", random_state=seed)
    elif algorithm == "Random Forest":
        classifier = RandomForestClassifier(n_estimators=64 if quick else 160, max_depth=9,
                                            min_samples_leaf=3, max_features="sqrt", n_jobs=1,
                                            class_weight=None if smote else "balanced_subsample",
                                            random_state=seed)
    else:
        classifier = BalancedXGBoost(n_estimators=80 if quick else 180, seed=seed, balance=not smote)
    steps = [("quality", SensorQualityFilter()), ("imputer", SimpleImputer(strategy="median")),
             ("scale", StandardScaler()), ("reduce", reducer)]
    if smote:
        try:
            from imblearn.over_sampling import SMOTE
            from imblearn.pipeline import Pipeline as SamplingPipeline
        except ImportError as exc:
            raise RuntimeError("SMOTE requires imbalanced-learn. Install the advanced dependencies.") from exc
        steps.append(("smote", SMOTE(k_neighbors=3, random_state=seed)))
        steps.append(("classifier", classifier))
        return SamplingPipeline(steps)
    return Pipeline(steps + [("classifier", classifier)])


def _transform(pipeline, X):
    """Apply inference-time transforms, deliberately skipping optional oversampling."""
    transformed = X
    for name in ["quality", "imputer", "scale", "reduce"]:
        step = pipeline.named_steps[name]
        if not isinstance(step, str):
            transformed = step.transform(transformed)
    return np.asarray(transformed)


def _metrics(y, score, threshold):
    predicted = np.asarray(score) >= threshold
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "f2": float(fbeta_score(y, predicted, beta=2, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, score)),
        "average_precision": float(average_precision_score(y, score)),
        "false_positive_rate": float(fp / max(1, fp + tn)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def _choose_threshold(y, scores):
    precision, recall, thresholds = precision_recall_curve(y, scores)
    f2 = 5 * precision[:-1] * recall[:-1] / np.maximum(4 * precision[:-1] + recall[:-1], 1e-15)
    best = np.flatnonzero(np.isclose(f2, np.max(f2), rtol=1e-10, atol=1e-12))[-1]
    return float(thresholds[best])


def _candidate_features(pipeline, X_train, y_train, count=24):
    quality = pipeline.named_steps["quality"]
    raw_indices = np.flatnonzero(quality.get_support())
    reducer = pipeline.named_steps["reduce"]
    estimator = pipeline.named_steps["classifier"]
    if isinstance(reducer, AdaptiveSelectKBest):
        indices = raw_indices[reducer.get_support()]
    else:
        indices = raw_indices
    if isinstance(estimator, LogisticRegression):
        weight = estimator.coef_[0]
        if isinstance(reducer, PCA):
            weight = weight @ reducer.components_
        importance = np.abs(weight)
    elif not isinstance(reducer, PCA) and hasattr(estimator, "feature_importances_"):
        importance = np.asarray(estimator.feature_importances_)
    else:
        imputed = pipeline.named_steps["imputer"].transform(quality.transform(X_train))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            importance, _ = f_classif(imputed, y_train)
        importance = np.nan_to_num(importance, nan=0, posinf=0, neginf=0)
        indices = raw_indices
    return indices[np.argsort(importance)[::-1][:min(count, len(indices))]]


def _raw_medians(X_train):
    medians = np.zeros(X_train.shape[1], dtype=float)
    for j in range(X_train.shape[1]):
        finite = X_train[:, j][np.isfinite(X_train[:, j])]
        medians[j] = float(np.median(finite)) if finite.size else 0.0
    return medians


def _perturbation_explanations(pipeline, rows, medians, candidates, names, limit=10):
    """Observed probability minus probability with one sensor set to a train median.

    These are local sensitivity values. They are neither additive SHAP values nor
    interventions establishing physical causality. Correlations limit interpretation.
    """
    rows = np.asarray(rows, float)
    probabilities = pipeline.predict_proba(rows)[:, 1]
    perturbed = np.repeat(rows, len(candidates), axis=0)
    for row_number in range(len(rows)):
        locations = row_number * len(candidates) + np.arange(len(candidates))
        perturbed[locations, candidates] = medians[candidates]
    other = pipeline.predict_proba(perturbed)[:, 1].reshape(len(rows), len(candidates))
    changes = probabilities[:, None] - other
    explanations = []
    for i, row in enumerate(rows):
        order = np.argsort(np.abs(changes[i]))[::-1][:limit]
        explanations.append([
            {"feature": names[int(candidates[j])],
             "value": float(row[candidates[j]]) if np.isfinite(row[candidates[j]]) else None,
             "baseline": float(medians[candidates[j]]), "contribution": float(changes[i, j]),
             "method": "median_replacement"}
            for j in order
        ])
    return explanations, changes


def export_portable_model(pipeline, threshold, feature_names, mode, candidates, medians) -> dict:
    """Export only numeric inference parameters; no executable pickle is required in a browser."""
    quality = pipeline.named_steps["quality"]
    scaler = pipeline.named_steps["scale"]
    reducer = pipeline.named_steps["reduce"]
    classifier = pipeline.named_steps["classifier"]
    reduction: dict[str, Any] = {"type": "none"}
    if isinstance(reducer, AdaptiveSelectKBest):
        reduction = {"type": "select", "indices": np.flatnonzero(reducer.get_support()).tolist()}
    elif isinstance(reducer, PCA):
        reduction = {"type": "pca", "mean": reducer.mean_.tolist(),
                     "components": reducer.components_.tolist()}
    if isinstance(classifier, LogisticRegression):
        model = {"type": "logistic", "coefficients": classifier.coef_[0].tolist(),
                 "intercept": float(classifier.intercept_[0])}
    elif isinstance(classifier, RandomForestClassifier):
        trees = []
        for estimator in classifier.estimators_:
            tree = estimator.tree_
            values = tree.value[:, 0, :]
            denominator = np.maximum(values.sum(axis=1), 1e-15)
            trees.append({"children_left": tree.children_left.tolist(),
                          "children_right": tree.children_right.tolist(),
                          "feature": tree.feature.tolist(), "threshold": tree.threshold.tolist(),
                          "probability": (values[:, 1] / denominator).tolist()})
        model = {"type": "random_forest", "trees": trees}
    elif isinstance(classifier, BalancedXGBoost):
        booster = classifier.model_.get_booster()
        trees = [json.loads(value) for value in booster.get_dump(dump_format="json")]

        def at_zero(node):
            if "leaf" in node:
                return float(node["leaf"])
            branch = node["yes"] if 0.0 < node["split_condition"] else node["no"]
            return at_zero(next(child for child in node["children"] if child["nodeid"] == branch))

        zero = np.zeros((1, classifier.n_features_in_), dtype=np.float32)
        margin = float(classifier.model_.predict(zero, output_margin=True)[0])
        model = {"type": "xgboost", "base_margin": margin - sum(at_zero(tree) for tree in trees),
                 "trees": trees}
    else:
        raise TypeError(f"Portable export does not support {type(classifier).__name__}.")
    return {
        "schema_version": 1, "task": "binary_sensor", "mode": mode,
        "feature_names": feature_names, "n_features": len(feature_names), "threshold": threshold,
        "kept_indices": np.flatnonzero(quality.get_support()).tolist(),
        "imputer_medians": pipeline.named_steps["imputer"].statistics_.tolist(),
        "scale_mean": scaler.mean_.tolist(), "scale_std": scaler.scale_.tolist(),
        "reduction": reduction, "model": model,
        "candidate_indices": candidates.tolist(), "raw_medians": medians.tolist(),
        "score_note": "Classifier score; not a calibrated manufacturing failure probability.",
    }


def predict_portable_sensor(portable: dict, rows: Any) -> np.ndarray:
    """Reference interpreter used to verify exported browser-model fidelity."""
    X = _numeric_array(rows, portable["n_features"])
    X = X[:, portable["kept_indices"]]
    X = np.where(np.isnan(X), np.asarray(portable["imputer_medians"]), X)
    X = (X - np.asarray(portable["scale_mean"])) / np.asarray(portable["scale_std"])
    reduction = portable["reduction"]
    if reduction["type"] == "select":
        X = X[:, reduction["indices"]]
    elif reduction["type"] == "pca":
        X = (X - np.asarray(reduction["mean"])) @ np.asarray(reduction["components"]).T
    model = portable["model"]
    if model["type"] == "logistic":
        return expit(X @ np.asarray(model["coefficients"]) + model["intercept"])
    if model["type"] == "random_forest":
        # sklearn trees use float32 inputs, including near-threshold comparisons.
        X = X.astype(np.float32)
        output = np.zeros(len(X))
        for tree in model["trees"]:
            nodes = np.zeros(len(X), dtype=int)
            for i, row in enumerate(X):
                node = 0
                while tree["children_left"][node] != -1:
                    node = (tree["children_left"][node] if row[tree["feature"][node]] <= tree["threshold"][node]
                            else tree["children_right"][node])
                nodes[i] = node
            output += np.asarray(tree["probability"])[nodes]
        return output / len(model["trees"])
    if model["type"] == "xgboost":
        X = X.astype(np.float32)

        def walk(tree, row):
            if "leaf" in tree:
                return float(tree["leaf"])
            split = str(tree["split"])
            index = int(split[1:] if split.startswith("f") else split)
            branch = tree["yes"] if row[index] < np.float32(tree["split_condition"]) else tree["no"]
            return walk(next(child for child in tree["children"] if child["nodeid"] == branch), row)

        return np.asarray([expit(model["base_margin"] + sum(walk(tree, row) for tree in model["trees"]))
                           for row in X])
    raise ValueError("Unknown portable model type.")


def _shap_report(pipeline, background, rows, sample_ids, names):
    try:
        import shap
    except ImportError:
        return {"enabled": True, "available": False, "reason": "Install shap from the advanced dependencies."}
    estimator = pipeline.named_steps["classifier"]
    reducer = pipeline.named_steps["reduce"]
    clean_names = np.asarray(names)[pipeline.named_steps["quality"].get_support()]
    if isinstance(reducer, AdaptiveSelectKBest):
        transformed_names = clean_names[reducer.get_support()].tolist()
    elif isinstance(reducer, PCA):
        transformed_names = [f"PC{i + 1}" for i in range(reducer.n_components_)]
    else:
        transformed_names = clean_names.tolist()
    transformed = _transform(pipeline, rows)
    background = _transform(pipeline, background)
    try:
        if isinstance(estimator, LogisticRegression):
            explainer = shap.LinearExplainer(estimator, background)
            units = "log_odds"
        else:
            raw_estimator = estimator.model_ if isinstance(estimator, BalancedXGBoost) else estimator
            explainer = shap.TreeExplainer(raw_estimator)
            units = "log_odds" if isinstance(estimator, BalancedXGBoost) else "probability"
        values = np.asarray(explainer.shap_values(transformed))
        expected = np.asarray(explainer.expected_value)
        if values.ndim == 3:
            values = values[:, :, 1]
        if expected.ndim:
            expected = expected[-1]
        if values.shape != transformed.shape:
            raise ValueError(f"Unsupported SHAP shape {values.shape}; expected {transformed.shape}.")
        samples = []
        for row_number, sample_id in enumerate(sample_ids):
            order = np.argsort(np.abs(values[row_number]))[::-1][:12]
            samples.append({"id": sample_id, "base_value": float(expected),
                            "contributions": [{"feature": transformed_names[j],
                                               "value": float(transformed[row_number, j]),
                                               "contribution": float(values[row_number, j])} for j in order],
                            "omitted_contribution_sum": float(values[row_number].sum() - values[row_number, order].sum())})
        return {"enabled": True, "available": True, "method": type(explainer).__name__,
                "space": "principal_components" if isinstance(reducer, PCA) else "original_sensors",
                "units": units, "samples": samples,
                "note": "SHAP explains model output, not causal responsibility. PCA SHAP values refer to components, not physical sensors."}
    except Exception as exc:
        return {"enabled": True, "available": False, "reason": f"{type(exc).__name__}: {exc}"}


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    return value


def _write_json(path, payload):
    path.write_text(json.dumps(_json_safe(payload), separators=(",", ":"), allow_nan=False), encoding="utf-8")


def train_sensor(data_dir: str | Path | None, output_dir: str | Path, demo: bool = False,
                 seed: int = 42, quick: bool = False, split_strategy: str = "stratified",
                 include_xgboost: bool = True, tune: bool = False, smote: bool = False,
                 include_shap: bool = False) -> dict[str, Any]:
    """Run reproducible 60/20/20 experiments and save report, Python and JSON models.

    ``quick`` reduces forest/boosting tree counts and synthetic sample count, but
    still runs every requested algorithm/reducer combination. ``tune`` performs
    inner stratified CV on the training partition only. No silent real-to-demo
    fallback is permitted: missing real data produce an actionable error.
    """
    started = time.perf_counter()
    if not demo and data_dir is None:
        raise ValueError("Provide a SECOM data directory or set demo=True explicitly.")
    data = generate_demo_data(n_samples=800 if quick else 1200, seed=seed) if demo else load_secom(data_dir)
    X, y, names = data["X"], data["y"], data["feature_names"]
    train_idx, val_idx, test_idx = _split_indices(y, data["timestamps"], seed, split_strategy)
    X_train, X_val, X_test = X[train_idx], X[val_idx], X[test_idx]
    y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]
    algorithms = ["Logistic Regression", "Random Forest"]
    skipped = []
    if include_xgboost:
        try:
            import xgboost  # noqa: F401
            algorithms.append("XGBoost")
        except ImportError:
            skipped.append({"algorithm": "XGBoost", "reason": "Install xgboost from the advanced dependencies."})
    if smote and np.min(np.bincount(y_train)) < 8:
        raise ValueError("SMOTE with inner validation needs at least eight training examples per class.")
    fitted, records, validation_scores = {}, [], {}
    for algorithm in algorithms:
        for reduction in ["None", "SelectKBest", "PCA"]:
            model_id = algorithm.lower().replace(" ", "_") + "__" + reduction.lower()
            pipeline = _build_pipeline(algorithm, reduction, seed, quick, smote)
            tick = time.perf_counter()
            cv_summary = None
            if tune:
                if algorithm == "Logistic Regression":
                    grid = {"classifier__C": [0.03, 0.15, 1.0]}
                elif algorithm == "Random Forest":
                    grid = {"classifier__max_depth": [5, 9], "classifier__min_samples_leaf": [3, 6]}
                else:
                    grid = {"classifier__max_depth": [2, 3], "classifier__learning_rate": [0.03, 0.07]}
                search = GridSearchCV(pipeline, grid, scoring="average_precision", n_jobs=1,
                                      cv=StratifiedKFold(3, shuffle=True, random_state=seed), refit=True,
                                      error_score="raise")
                search.fit(X_train, y_train)
                pipeline = search.best_estimator_
                cv_summary = {"folds": 3, "mean_ap": float(search.best_score_), "params": search.best_params_}
            else:
                pipeline.fit(X_train, y_train)
            elapsed = time.perf_counter() - tick
            scores = pipeline.predict_proba(X_val)[:, 1]
            threshold = _choose_threshold(y_val, scores)
            dimensions = _transform(pipeline, X_train[:1]).shape[1]
            record = {"id": model_id, "algorithm": algorithm, "reduction": reduction,
                      "dimensions": int(dimensions), "validation_ap": float(average_precision_score(y_val, scores)),
                      "validation": _metrics(y_val, scores, threshold), "threshold": threshold,
                      "train_seconds": elapsed, "cv": cv_summary}
            records.append(record)
            fitted[model_id] = pipeline
            validation_scores[model_id] = scores
            print(f"[sensor] {algorithm} / {reduction}: validation AP={record['validation_ap']:.4f}, {dimensions} dimensions", flush=True)
    # Freeze both selections before any test-set score is computed.
    best_record = max(records, key=lambda item: item["validation_ap"])
    best_id = best_record["id"]
    best = fitted[best_id]
    threshold = best_record["threshold"]
    test_scores = {}
    for record in records:
        pipeline = fitted[record["id"]]
        tick = time.perf_counter()
        score = pipeline.predict_proba(X_test)[:, 1]
        record["inference_ms"] = (time.perf_counter() - tick) * 1000 / len(X_test)
        record["test"] = _metrics(y_test, score, record["threshold"])
        record["confusion"] = [[record["test"]["tn"], record["test"]["fp"]],
                                [record["test"]["fn"], record["test"]["tp"]]]
        test_scores[record["id"]] = score
    candidates = _candidate_features(best, X_train, y_train)
    medians = _raw_medians(X_train)
    importance_rows = X_val[:min(48, len(X_val))]
    _, sensitivity = _perturbation_explanations(best, importance_rows, medians, candidates, names)
    global_importance = np.abs(sensitivity).mean(axis=0)
    order = np.argsort(global_importance)[::-1]
    importance = [{"feature": names[int(candidates[j])], "value": float(global_importance[j]),
                   "method": "mean_absolute_median_replacement", "evaluation_split": "validation"}
                  for j in order[:20]]

    sample_count = min(48, len(test_idx))
    # A deterministic subset, not a hand-picked display of successful predictions.
    sample_local = np.sort(np.random.default_rng(seed + 9).choice(len(test_idx), sample_count, replace=False))
    sample_explanations, _ = _perturbation_explanations(best, X_test[sample_local], medians, candidates, names)
    samples = []
    for display_id, local in enumerate(sample_local):
        raw_id = int(test_idx[local])
        samples.append({"id": f"SECOM-{raw_id + 1:04d}" if not demo else f"DEMO-{raw_id + 1:04d}",
                        "row_index": raw_id, "timestamp": str(data["timestamps"][raw_id]),
                        "y_true": int(y_test[local]), "score": float(test_scores[best_id][local]),
                        "prediction": int(test_scores[best_id][local] >= threshold), "split": "test",
                        "values": X_test[local].tolist(), "explanation": sample_explanations[display_id]})

    # Diagnostic PCA is fitted on the training partition and then transforms all splits.
    quality = best.named_steps["quality"]
    preprocessed = best.named_steps["scale"].transform(best.named_steps["imputer"].transform(quality.transform(X)))
    if isinstance(best.named_steps["reduce"], PCA):
        projection = best.named_steps["reduce"]
    else:
        projection = PCA(n_components=0.95, svd_solver="full").fit(preprocessed[train_idx])
    coordinates = projection.transform(preprocessed)
    split_lookup = {int(i): "train" for i in train_idx}
    split_lookup.update({int(i): "validation" for i in val_idx})
    split_lookup.update({int(i): "test" for i in test_idx})
    pca = {
        "n_components": int(projection.n_components_), "input_dimensions": int(preprocessed.shape[1]),
        "target_variance": 0.95, "explained_variance": projection.explained_variance_ratio_.tolist(),
        "cumulative_variance": np.cumsum(projection.explained_variance_ratio_).tolist(),
        "fitted_on": "train", "scatter": [{"x": float(coordinates[i, 0]),
                                             "y": float(coordinates[i, 1]) if coordinates.shape[1] > 1 else 0.0,
                                             "label": int(y[i]), "split": split_lookup[i], "row_index": i}
                                            for i in range(len(X))],
    }
    thresholds = sorted(set(np.linspace(0.01, 0.99, 50).tolist() + [threshold]))
    threshold_curve = [{"threshold": float(value), **_metrics(y_val, validation_scores[best_id], value)}
                       for value in thresholds]
    packages = {}
    for package in ["numpy", "pandas", "scipy", "scikit-learn", "joblib", "xgboost", "shap", "imbalanced-learn"]:
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    portable = export_portable_model(best, threshold, names, data["dataset"]["mode"], candidates, medians)
    exported_score = predict_portable_sensor(portable, X_test[:min(24, len(X_test))])
    export_error = float(np.max(np.abs(exported_score - test_scores[best_id][:len(exported_score)])))
    if export_error > 2e-5:
        raise RuntimeError(f"Portable model verification failed: maximum probability difference {export_error}.")
    shap_summary = (_shap_report(best, X_train[:min(64, len(X_train))], X_test[sample_local[:12]],
                                 [s["id"] for s in samples[:12]], names)
                    if include_shap else {"enabled": False, "available": False,
                                          "reason": "Enable include_shap or --shap to generate SHAP explanations."})
    report = {
        "schema_version": 1, "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": data["dataset"], "seed": seed, "packages": packages,
        "split": {"strategy": split_strategy, "train": len(train_idx), "validation": len(val_idx),
                  "test": len(test_idx), "train_positive": int(y_train.sum()),
                  "validation_positive": int(y_val.sum()), "test_positive": int(y_test.sum()),
                  "train_indices": train_idx.tolist(), "validation_indices": val_idx.tolist(),
                  "test_indices": test_idx.tolist(),
                  "note": ("Random stratification measures held-out dataset performance; it does not simulate future production drift."
                           if split_strategy == "stratified" else "Ordered by recorded test timestamps; an exploratory future-period estimate.")},
        "best_model": best_id, "threshold": threshold,
        "selection": {"model": "highest validation average precision", "threshold": "highest validation F2; tie chooses larger threshold",
                      "holdout": "Test evaluated after model and threshold were frozen.",
                      "hyperparameter_search": "3-fold training-only GridSearchCV" if tune else "Fixed reproducible parameters"},
        "class_handling": "training-only SMOTE" if smote else "balanced class weighting",
        "models": records, "skipped_models": skipped, "pca": pca, "samples": samples,
        "importance": importance, "importance_note": "Mean absolute score change across up to 48 validation rows when each candidate sensor is replaced by its training median. Only model-ranked candidate sensors are inspected.",
        "threshold_curve": threshold_curve, "threshold_curve_split": "validation",
        "test_predictions": [{"row_index": int(raw), "y_true": int(y_test[i]), "score": float(test_scores[best_id][i])}
                             for i, raw in enumerate(test_idx)],
        "holdout_predictions": [{"id": f"SECOM-{int(raw) + 1:04d}" if not demo else f"DEMO-{int(raw) + 1:04d}",
                                  "row_index": int(raw), "y_true": int(y_test[i]), "score": float(test_scores[best_id][i])}
                                 for i, raw in enumerate(test_idx)],
        "validation_predictions": [{"row_index": int(raw), "y_true": int(y_val[i]), "score": float(validation_scores[best_id][i])}
                                   for i, raw in enumerate(val_idx)],
        "quality": {"raw_dimensions": X.shape[1], "usable_dimensions": int(quality.get_support().sum()),
                    "dropped_dimensions": int((~quality.get_support()).sum()),
                    "removed_features": np.asarray(names)[~quality.get_support()].tolist(),
                    "max_missing_fraction": quality.max_missing, "fitted_on": "train"},
        "explanation_method": "median_replacement",
        "explanation_note": "Replacing one input with a training median is a sensitivity probe. Contributions do not sum to the score, are affected by correlated inputs, and do not prove physical root causes.",
        "shap": shap_summary, "portable_verification_max_error": export_error,
        "score_note": "Scores are not calibrated probabilities. Threshold and F2 reflect a recall-oriented classroom experiment, not a validated factory operating policy.",
        "elapsed_seconds": time.perf_counter() - started,
    }
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    bundle = {"pipeline": best, "threshold": threshold, "feature_names": names,
              "train_medians": medians, "candidate_indices": candidates,
              "model_id": best_id, "mode": data["dataset"]["mode"], "metadata": data["dataset"],
              "packages": packages}
    joblib.dump(bundle, output / "sensor_model.joblib", compress=3)
    _write_json(output / "sensor_portable.json", portable)
    _write_json(output / "sensor_report.json", report)
    return _json_safe(report)


def predict_sensor(model_path: str | Path, rows: Any) -> dict[str, Any]:
    """Predict from a trusted, locally trained artifact; never load a client-supplied pickle."""
    bundle = joblib.load(Path(model_path))
    X = _numeric_array(rows, len(bundle["feature_names"]))
    if len(X) > 10000:
        raise ValueError("Submit at most 10,000 sensor rows per prediction call.")
    pipeline = bundle["pipeline"]
    probabilities = pipeline.predict_proba(X)[:, 1]
    explanations, _ = _perturbation_explanations(pipeline, X, bundle["train_medians"],
                                                bundle["candidate_indices"], bundle["feature_names"])
    return {"model": bundle["model_id"], "threshold": float(bundle["threshold"]),
            "source_mode": bundle["mode"], "explanation_method": "median_replacement",
            "predictions": [{"score": float(probability), "prediction": int(probability >= bundle["threshold"]),
                             "explanation": explanations[i]} for i, probability in enumerate(probabilities)]}
