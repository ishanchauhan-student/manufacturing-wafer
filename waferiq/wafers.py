"""Reproducible WM-811K training, safe data conversion and map inference.

Real and synthetic observations are never pooled. The original pickle is only
opened by ``convert_wm811k(..., trusted_pickle=True)``; the application reads
numeric NPZ files with ``allow_pickle=False``. Splits are lot-disjoint and exact
duplicate maps are removed before splitting.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CLASSES = ["none", "Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc",
           "Random", "Scratch", "Near-full"]
DATASET_URL = "https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map"
FEATURE_VERSION = "wafer-spatial-v1"
FEATURE_NAMES = (["fail_fraction"] + [f"radial_density_{i}" for i in range(5)]
                 + [f"sector_density_{i}" for i in range(8)]
                 + [f"quadrant_density_{i}" for i in range(4)]
                 + ["centroid_x", "centroid_y", "spread_x", "spread_y",
                    "covariance_xy", "anisotropy", "row_peak_density",
                    "column_peak_density", "row_density_std", "column_density_std",
                    "center_fail_share", "edge_fail_share", "bbox_width",
                    "bbox_height", "bbox_area", "horizontal_neighbor_rate",
                    "vertical_neighbor_rate", "diagonal_neighbor_rate", "map_aspect_ratio"])


def _json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json(value.tolist())
    if isinstance(value, np.generic):
        return _json(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _save_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(_json(payload), separators=(",", ":"), allow_nan=False), encoding="utf-8")


def validate_map(wafer_map: Any) -> np.ndarray:
    """Require an actual categorical die map; reject arbitrary photo intensities."""
    try:
        a = np.asarray(wafer_map)
    except (ValueError, TypeError) as exc:
        raise ValueError("Wafer map must be a rectangular 2D array.") from exc
    if a.ndim != 2 or min(a.shape) < 5 or max(a.shape) > 1024:
        raise ValueError("Wafer maps must be 2D, with each side between 5 and 1024 cells.")
    if a.dtype.kind not in "biuf" or not np.isfinite(a).all() or not np.isin(a, [0, 1, 2]).all():
        raise ValueError("Map values must be 0 (outside), 1 (pass), or 2 (fail).")
    if not (a > 0).any():
        raise ValueError("A wafer map must contain at least one valid die.")
    return a.astype(np.uint8, copy=False)


def resize_map(wafer_map: Any, size: int = 40) -> np.ndarray:
    """Nearest-neighbor resize preserves discrete die categories."""
    a = validate_map(wafer_map)
    iy = np.minimum((np.arange(size) * a.shape[0] / size).astype(int), a.shape[0] - 1)
    ix = np.minimum((np.arange(size) * a.shape[1] / size).astype(int), a.shape[1] - 1)
    return a[iy[:, None], ix[None, :]]


def extract_features(wafer_map: Any) -> np.ndarray:
    """37 spatial descriptors with a dependency-free JavaScript counterpart.

    Counts use *valid dies* as their denominator. Spread and bounding-box
    measurements use wafer-radius-normalized coordinates, not pixel counts.
    Neighbor rates count adjacent defect pairs / possible valid-die pairs.
    """
    a = validate_map(wafer_map)
    h, w = a.shape
    yy, xx = np.indices(a.shape)
    radius = max(h, w) / 2.0
    x = (xx - (w - 1) / 2.0) / radius
    y = (yy - (h - 1) / 2.0) / radius
    r = np.sqrt(x * x + y * y)
    valid = a > 0
    fail = a == 2
    n = int(fail.sum())

    def density(region: np.ndarray) -> float:
        denom = int(np.count_nonzero(valid & region))
        return float(np.count_nonzero(fail & region) / denom) if denom else 0.0

    features = [float(n / valid.sum())]
    radial = np.minimum((r * 5).astype(int), 4)
    features += [density(radial == i) for i in range(5)]
    sectors = np.minimum(((np.arctan2(y, x) + np.pi) / (2 * np.pi) * 8).astype(int), 7)
    features += [density(sectors == i) for i in range(8)]
    quadrants = (x >= 0).astype(int) + 2 * (y >= 0).astype(int)
    features += [density(quadrants == i) for i in range(4)]
    if n:
        dx, dy = x[fail], y[fail]
        cx, cy = float(dx.mean()), float(dy.mean())
        vx, vy = float(np.mean((dx - cx) ** 2)), float(np.mean((dy - cy) ** 2))
        cov = float(np.mean((dx - cx) * (dy - cy)))
        anisotropy = math.sqrt((vx - vy) ** 2 + 4 * cov * cov) / (vx + vy + 1e-12)
        bw = float(dx.max() - dx.min() + 1 / radius) / 2
        bh = float(dy.max() - dy.min() + 1 / radius) / 2
    else:
        cx = cy = vx = vy = cov = anisotropy = bw = bh = 0.0
    features += [cx, cy, math.sqrt(vx), math.sqrt(vy), cov, anisotropy]
    rows = np.divide(fail.sum(axis=1), valid.sum(axis=1), out=np.zeros(h), where=valid.sum(axis=1) > 0)
    cols = np.divide(fail.sum(axis=0), valid.sum(axis=0), out=np.zeros(w), where=valid.sum(axis=0) > 0)
    features += [float(rows.max()), float(cols.max()), float(rows.std()), float(cols.std()),
                 float(np.count_nonzero(fail & (r < .35)) / n) if n else 0.0,
                 float(np.count_nonzero(fail & (r >= .75)) / n) if n else 0.0, bw, bh, bw * bh]
    for axis in ["horizontal", "vertical", "diagonal"]:
        if axis == "horizontal":
            v1, v2, f1, f2 = valid[:, :-1], valid[:, 1:], fail[:, :-1], fail[:, 1:]
        elif axis == "vertical":
            v1, v2, f1, f2 = valid[:-1, :], valid[1:, :], fail[:-1, :], fail[1:, :]
        else:
            v1, v2, f1, f2 = valid[:-1, :-1], valid[1:, 1:], fail[:-1, :-1], fail[1:, 1:]
        denom = int(np.count_nonzero(v1 & v2))
        features.append(float(np.count_nonzero(f1 & f2) / denom) if denom else 0.0)
    features.append(float(w / h))
    return np.asarray(features, dtype=np.float64)


def generate_demo_wafers(n_per_class: int = 90, size: int = 40, seed: int = 42) -> dict:
    """Create teaching data, deliberately distinct from WM-811K benchmark data."""
    if n_per_class < 15:
        raise ValueError("Use at least 15 examples per class for group-disjoint demo splits.")
    rng = np.random.default_rng(seed)
    yy, xx = np.indices((size, size))
    x, y = (xx - (size - 1) / 2) / (size / 2), (yy - (size - 1) / 2) / (size / 2)
    r = np.sqrt(x * x + y * y)
    valid = r < .96
    maps, labels, groups, ids = [], [], [], []
    for label in CLASSES:
        for j in range(n_per_class):
            a = np.where(valid, 1, 0).astype(np.uint8)
            theta = rng.uniform(-np.pi, np.pi)
            u, v = x * np.cos(theta) + y * np.sin(theta), -x * np.sin(theta) + y * np.cos(theta)
            background = rng.uniform(.002, .025)
            p = np.full(a.shape, background)
            if label == "Center":
                region = (x - rng.normal(0, .045)) ** 2 + (y - rng.normal(0, .045)) ** 2 < rng.uniform(.16, .32) ** 2
            elif label == "Donut":
                inner = rng.uniform(.32, .47)
                region = (r > inner) & (r < inner + rng.uniform(.12, .22))
            elif label == "Edge-Loc":
                region = (u > rng.uniform(.62, .79)) & (np.abs(v) < rng.uniform(.22, .46))
            elif label == "Edge-Ring":
                region = r > rng.uniform(.77, .88)
            elif label == "Loc":
                cx, cy = np.cos(theta) * rng.uniform(.35, .65), np.sin(theta) * rng.uniform(.35, .65)
                region = (x - cx) ** 2 + (y - cy) ** 2 < rng.uniform(.16, .29) ** 2
            elif label == "Random":
                region = valid
                p[:] = rng.uniform(.08, .24)
            elif label == "Scratch":
                region = (np.abs(v - rng.uniform(-.25, .25)) < rng.uniform(.02, .055)) & (np.abs(u) < rng.uniform(.65, .95))
            elif label == "Near-full":
                region = valid
            else:
                region = np.zeros_like(valid)
            if label not in ["none", "Random"]:
                p[region] = rng.uniform(.65, .93) if label != "Near-full" else rng.uniform(.72, .97)
            a[(rng.random(a.shape) < p) & valid] = 2
            maps.append(a)
            labels.append(label)
            # Every synthetic lot contains examples of every class.
            groups.append(f"SYNTHETIC-LOT-{j // 5:04d}")
            ids.append(f"SYN-{CLASSES.index(label):02d}-{j:04d}")
    return {"maps": np.stack(maps), "labels": np.asarray(labels), "groups": np.asarray(groups),
            "ids": np.asarray(ids), "metadata": {"mode": "synthetic", "source": "Seeded synthetic wafer-pattern generator",
            "seed": seed, "warning": "Teaching data only; these results are not WM-811K benchmark performance."}}


def _label(value: Any) -> str | None:
    """Unwrap the nested MATLAB-origin strings in LSWMD.pkl."""
    if isinstance(value, (np.ndarray, list, tuple)):
        if np.size(value) == 0:
            return None
        return _label(np.asarray(value, dtype=object).flat[0])
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    normalized = str(value).strip().lower().replace("_", "-")
    aliases = {x.lower(): x for x in CLASSES}
    aliases.update({"near-full": "Near-full", "nearfull": "Near-full", "normal": "none", "local": "Loc"})
    return aliases.get(normalized)


def convert_wm811k(input_path: Path, output_path: Path, trusted_pickle: bool = False,
                   max_samples: int | None = None, seed: int = 42) -> dict:
    """Convert a trusted original Kaggle pickle to a non-executable NPZ archive.

    Pandas must deserialize the original pickle in memory before selection; the
    sample cap limits output/feature memory, not the pickle's peak memory.
    Unlabeled rows are excluded, never relabeled as healthy. ``trianTestLabel``
    is recorded but fresh lot-disjoint splits are used for honest evaluation.
    """
    if not trusted_pickle:
        raise ValueError("Pickles can execute code. Only convert the trusted original WM-811K download using --trusted-pickle.")
    input_path, output_path = Path(input_path), Path(output_path)
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    if output_path.suffix.lower() != ".npz":
        raise ValueError("The converted output must have a .npz extension.")
    df = pd.read_pickle(input_path)
    required = {"waferMap", "failureType", "lotName"}
    if not isinstance(df, pd.DataFrame) or not required.issubset(df.columns):
        raise ValueError("Expected WM-811K columns waferMap, failureType, and lotName.")
    labels = df["failureType"].map(_label)
    indices = np.flatnonzero(labels.notna().to_numpy())
    if max_samples is not None and max_samples < len(indices):
        if max_samples < len(CLASSES) * 15:
            raise ValueError("max_samples must be at least 135 to support all-class evaluation.")
        rng = np.random.default_rng(seed)
        # A random sample preserves prevalence. Reserve rare-class examples to
        # retain a usable educational subset; record this selection explicitly.
        selected = []
        for c in CLASSES:
            candidates = indices[labels.iloc[indices].to_numpy() == c]
            selected.extend(rng.choice(candidates, min(15, len(candidates)), replace=False).tolist())
        remaining = np.setdiff1d(indices, selected)
        selected.extend(rng.choice(remaining, max_samples - len(selected), replace=False).tolist())
        indices = np.asarray(sorted(selected), dtype=int)
    if not len(indices):
        raise ValueError("No labeled wafer maps found in this input.")
    maps, out_labels, groups, ids, official = [], [], [], [], []
    invalid_maps: dict[str, int] = {}
    for i in indices:
        row = df.iloc[int(i)]
        lot = row["lotName"]
        if isinstance(lot, (list, tuple, np.ndarray)):
            lot = np.asarray(lot).flat[0] if np.size(lot) else ""
        if pd.isna(lot) or not str(lot).strip():
            raise ValueError(f"Missing lotName at row {i}; safe group splitting is not possible.")
        try:
            resized = resize_map(row["waferMap"])
        except ValueError as exc:
            reason = str(exc)
            invalid_maps[reason] = invalid_maps.get(reason, 0) + 1
            continue
        maps.append(resized)
        out_labels.append(labels.iloc[int(i)])
        groups.append(str(lot))
        ids.append(f"WM-{i:07d}")
        split = row.get("trianTestLabel", row.get("trainTestLabel", ""))
        if isinstance(split, (list, tuple, np.ndarray)):
            split = np.asarray(split).flat[0] if np.size(split) else ""
        official.append(str(split))
    metadata = {"mode": "real", "source": DATASET_URL, "original_rows": int(len(df)),
                "labeled_rows": int(labels.notna().sum()), "converted_rows": len(maps),
                "excluded_unlabeled": int(labels.isna().sum()), "excluded_invalid_maps": sum(invalid_maps.values()),
                "invalid_map_reasons": invalid_maps, "resize": "nearest neighbor 40x40",
                "max_samples": max_samples, "seed": seed,
                "sampling": "all labeled maps" if max_samples is None or max_samples >= labels.notna().sum() else "random subset with at least 15 samples per available class",
                "official_split_usage": "Recorded for provenance; training uses a fresh lot-disjoint split."}
    if not maps:
        raise ValueError("No valid wafer maps remain after data-quality filtering.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, maps=np.stack(maps).astype(np.uint8), labels=np.asarray(out_labels, dtype="U16"),
                        groups=np.asarray(groups, dtype=str), ids=np.asarray(ids, dtype="U32"),
                        official_split=np.asarray(official, dtype=str), metadata=np.asarray(json.dumps(metadata)))
    return {**metadata, "path": str(output_path), "size_bytes": output_path.stat().st_size}


def load_wafer_data(data_path: Path) -> dict:
    data_path = Path(data_path)
    if data_path.suffix.lower() != ".npz":
        raise ValueError("Training accepts safe .npz files. First run prepare-wm on the trusted source pickle.")
    with np.load(data_path, allow_pickle=False) as data:
        required = {"maps", "labels", "groups"}
        if not required.issubset(data.files):
            raise ValueError("NPZ requires maps, labels, and groups arrays.")
        maps, labels, groups = data["maps"], data["labels"], data["groups"]
        ids = data["ids"] if "ids" in data.files else np.asarray([f"WM-{i:07d}" for i in range(len(maps))])
        metadata = json.loads(str(data["metadata"].item())) if "metadata" in data.files else {}
    if maps.ndim != 3 or min(maps.shape[1:]) < 5 or max(maps.shape[1:]) > 1024:
        raise ValueError("Expected a numeric N x H x W wafer-map array.")
    if not (len(maps) == len(labels) == len(groups) == len(ids)):
        raise ValueError("maps, labels, groups and ids must have equal lengths.")
    if labels.ndim != 1 or groups.ndim != 1 or not np.isin(maps, [0, 1, 2]).all():
        raise ValueError("Malformed labels/groups or map values outside 0, 1, 2.")
    if np.any(np.count_nonzero(maps, axis=(1, 2)) == 0):
        raise ValueError("Every map must contain valid dies.")
    canonical = [_label(v) for v in labels]
    if any(v is None for v in canonical):
        raise ValueError("NPZ contains unknown or unlabeled classes; convert using prepare-wm.")
    if any(not str(v).strip() or str(v).lower() in ["nan", "none"] for v in groups):
        raise ValueError("All observations need a valid manufacturing lot group.")
    metadata.setdefault("mode", "real")
    metadata.setdefault("source", DATASET_URL)
    return {"maps": maps.astype(np.uint8), "labels": np.asarray(canonical), "groups": groups.astype(str),
            "ids": ids.astype(str), "metadata": metadata}


def deduplicate(data: dict) -> tuple[dict, dict]:
    """Remove duplicate maps; remove *all* examples of label-conflicting maps."""
    buckets: dict[bytes, list[int]] = {}
    for i, a in enumerate(data["maps"]):
        digest = hashlib.sha256(np.asarray(a.shape, dtype=np.int32).tobytes() + a.tobytes()).digest()
        buckets.setdefault(digest, []).append(i)
    keep, duplicates, conflicts = [], 0, 0
    for indices in buckets.values():
        if len(set(data["labels"][indices])) > 1:
            conflicts += len(indices)
        else:
            keep.append(indices[0])
            duplicates += len(indices) - 1
    keep = np.asarray(sorted(keep), dtype=int)
    result = {k: v[keep] if k in ["maps", "labels", "groups", "ids"] else v for k, v in data.items()}
    return result, {"duplicate_rows_removed": duplicates, "conflicting_rows_removed": conflicts,
                    "deduplication": "Exact categorical map hash, before splitting; conflicting labels removed."}


def prepare_wafer_data(data_path: Path | None = None, demo: bool = False, seed: int = 42,
                       quick: bool = False, max_samples: int | None = None) -> dict:
    if demo:
        data = generate_demo_wafers(40 if quick else 90, seed=seed)
    elif data_path is not None:
        data = load_wafer_data(data_path)
    else:
        raise ValueError("Provide a converted WM-811K .npz file, or explicitly choose --demo.")
    data, quality = deduplicate(data)
    print(f"Wafer data: {len(data['maps']):,} unique labeled maps; "
          f"{quality['duplicate_rows_removed']:,} duplicate rows and {quality['conflicting_rows_removed']:,} conflicting rows removed.", flush=True)
    if max_samples is not None and max_samples < len(data["maps"]):
        if max_samples < 135:
            raise ValueError("max_samples must be at least 135.")
        rng = np.random.default_rng(seed)
        keep = []
        for c in CLASSES:
            ix = np.flatnonzero(data["labels"] == c)
            keep.extend(rng.choice(ix, min(15, len(ix)), replace=False).tolist())
        rest = np.setdiff1d(np.arange(len(data["maps"])), keep)
        keep.extend(rng.choice(rest, max_samples - len(keep), replace=False).tolist())
        keep = np.asarray(sorted(keep))
        data = {k: v[keep] if k in ["maps", "labels", "groups", "ids"] else v for k, v in data.items()}
        data["metadata"]["training_subset"] = {"max_samples": max_samples, "sampling": "random with rare-class reserve"}
    data["quality"] = quality
    return data


def split_wafer_data(labels: np.ndarray, groups: np.ndarray, seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select class-balanced candidate group splits using labels only.

    No estimator or prediction score participates in choosing the split.
    Groups and duplicate maps can never cross the evaluation boundaries.
    """
    labels, groups = np.asarray(labels), np.asarray(groups)
    if len(np.unique(groups)) < 6:
        raise ValueError("At least six manufacturing lots are required for separate train, validation and test sets.")
    classes = np.unique(labels)

    def choose(indices: np.ndarray, test_size: float, local_seed: int) -> tuple[np.ndarray, np.ndarray]:
        target = np.asarray([np.mean(labels[indices] == c) for c in classes])
        best = None
        splitter = GroupShuffleSplit(n_splits=80, test_size=test_size, random_state=local_seed)
        for a, b in splitter.split(indices, labels[indices], groups[indices]):
            ia, ib = indices[a], indices[b]
            if not len(ia) or not len(ib):
                continue
            missing_train = sum(not np.any(labels[ia] == c) for c in classes)
            missing_test = sum(not np.any(labels[ib] == c) for c in classes)
            frac = np.asarray([np.mean(labels[ib] == c) for c in classes])
            score = missing_train * 100 + missing_test * 10 + np.abs(frac - target).sum() + abs(len(ib) / len(indices) - test_size)
            if best is None or score < best[0]:
                best = (score, ia, ib)
        if best is None or any(not np.any(labels[best[1]] == c) for c in classes):
            raise ValueError("Unable to create a group-disjoint training split containing all classes. Use more lots.")
        return best[1], best[2]

    train_val, test = choose(np.arange(len(labels)), .2, seed)
    train, val = choose(train_val, .25, seed + 1)
    assert not (set(groups[train]) & set(groups[val]) or set(groups[train]) & set(groups[test]) or set(groups[val]) & set(groups[test]))
    return train, val, test


def _metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    return {"accuracy": float(accuracy_score(y, pred)), "macro_f1": float(f1_score(y, pred, labels=np.arange(len(CLASSES)), average="macro", zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred))}


def _export_model(model: Pipeline, data: dict) -> dict:
    steps = []
    for name, step in model.steps:
        if isinstance(step, StandardScaler):
            steps.append({"type": "standard_scaler", "mean": step.mean_, "scale": step.scale_})
        elif isinstance(step, PCA):
            steps.append({"type": "pca", "mean": step.mean_, "components": step.components_})
        elif isinstance(step, RandomForestClassifier):
            trees = []
            for estimator in step.estimators_:
                tree = estimator.tree_
                values = tree.value[:, 0, :]
                values = values / np.maximum(values.sum(axis=1, keepdims=True), 1e-12)
                # Only leaves contribute probabilities at inference. Omitting
                # unused internal-node vectors substantially reduces the static
                # browser artifact without changing any split or leaf value.
                leaf_values = [values[i].tolist() if tree.children_left[i] == -1 else None
                               for i in range(tree.node_count)]
                trees.append({"children_left": tree.children_left, "children_right": tree.children_right,
                              "feature": tree.feature, "threshold": tree.threshold, "values": leaf_values})
            steps.append({"type": "random_forest", "input_dtype": "float32", "classes": step.classes_, "trees": trees})
        elif isinstance(step, LogisticRegression):
            steps.append({"type": "logistic_regression", "classes": step.classes_, "coef": step.coef_, "intercept": step.intercept_})
        else:
            raise TypeError(f"Portable export does not support {type(step).__name__}.")
    return _json({"schema_version": 1, "kind": "wafer", "feature_version": FEATURE_VERSION,
                  "feature_names": FEATURE_NAMES, "classes": CLASSES, "steps": steps,
                  "input": {"encoding": {"0": "outside", "1": "pass", "2": "fail"}, "resize_to": 40,
                            "resize_algorithm": "nearest floor(index * source_size / 40)"},
                  "training_mode": data["metadata"]["mode"], "source": data["metadata"]["source"]})


def train_wafer(data_path: Path | None, output_dir: Path, demo: bool = False, seed: int = 42,
                quick: bool = False, max_samples: int | None = None) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    data = prepare_wafer_data(data_path, demo=demo, seed=seed, quick=quick, max_samples=max_samples)
    # A fixed nearest-neighbor input transform is shared by training and inference.
    data["maps"] = np.stack([resize_map(m) for m in data["maps"]])
    # A second deduplication also catches collisions introduced by resizing.
    data, resized_quality = deduplicate(data)
    quality = {**data["quality"], "post_resize_duplicates_removed": resized_quality["duplicate_rows_removed"],
               "post_resize_conflicts_removed": resized_quality["conflicting_rows_removed"]}
    y = np.asarray([CLASSES.index(c) for c in data["labels"]])
    train, val, test = split_wafer_data(y, data["groups"], seed)
    print(f"Extracting {len(FEATURE_NAMES)} spatial features; split train={len(train):,}, validation={len(val):,}, test={len(test):,}.", flush=True)
    X = np.stack([extract_features(m) for m in data["maps"]])
    candidates = [
        ("rf-spatial", "Random Forest", "Spatial features", Pipeline([("model", RandomForestClassifier(
            n_estimators=100 if quick else 240, max_depth=16, min_samples_leaf=2,
            class_weight="balanced_subsample", random_state=seed, n_jobs=min(4, os.cpu_count() or 1)))])),
        ("lr-spatial", "Logistic Regression", "Spatial features", Pipeline([("scale", StandardScaler()),
            ("model", LogisticRegression(C=1.0, class_weight="balanced", max_iter=1800, random_state=seed))])),
        ("lr-pca", "Logistic Regression", "PCA 95%", Pipeline([("scale", StandardScaler()),
            ("pca", PCA(n_components=.95, svd_solver="full")),
            ("model", LogisticRegression(C=1.0, class_weight="balanced", max_iter=1800, random_state=seed))])),
    ]
    fitted, summaries = {}, []
    for model_id, algorithm, reduction, model in candidates:
        print(f"Fitting wafer model {model_id}…", flush=True)
        start = time.perf_counter()
        model.fit(X[train], y[train])
        seconds = time.perf_counter() - start
        pred_val = model.predict(X[val])
        dimensions = int(model.named_steps["pca"].n_components_) if "pca" in model.named_steps else len(FEATURE_NAMES)
        summaries.append({"id": model_id, "algorithm": algorithm, "reduction": reduction, "dimensions": dimensions,
                          "validation_f1": float(f1_score(y[val], pred_val, labels=np.arange(9), average="macro", zero_division=0)),
                          "train_seconds": seconds})
        fitted[model_id] = model
        print(f"{model_id}: validation macro-F1={summaries[-1]['validation_f1']:.4f}; fit={seconds:.1f}s", flush=True)
    # Choose using validation only. Holdout scores are computed after this choice.
    best_summary = max(summaries, key=lambda r: r["validation_f1"])
    best_id = best_summary["id"]
    best = fitted[best_id]
    for summary in summaries:
        model = fitted[summary["id"]]
        start = time.perf_counter()
        pred = model.predict(X[test])
        summary["inference_ms"] = (time.perf_counter() - start) * 1000 / len(test)
        summary["test"] = _metrics(y[test], pred)
        summary["confusion"] = confusion_matrix(y[test], pred, labels=np.arange(9)).tolist()
    pred_test = best.predict(X[test])
    probabilities = best.predict_proba(X[test])
    classifier = best.named_steps["model"]
    class_indices = classifier.classes_.astype(int)
    class_report = classification_report(y[test], pred_test, labels=np.arange(9), target_names=CLASSES,
                                         output_dict=True, zero_division=0)
    per_class = [{"name": c, "precision": class_report[c]["precision"], "recall": class_report[c]["recall"],
                  "f1": class_report[c]["f1-score"], "support": int(class_report[c]["support"])} for c in CLASSES]
    # The inspector samples are held-out observations, never training examples.
    samples = []
    for class_id, c in enumerate(CLASSES):
        positions = np.flatnonzero(y[test] == class_id)[:3]
        for position in positions:
            index = test[position]
            probs = {CLASSES[int(k)]: float(v) for k, v in zip(class_indices, probabilities[position])}
            samples.append({"id": str(data["ids"][index]), "label": c, "predicted": CLASSES[int(pred_test[position])],
                            "confidence": float(probabilities[position].max()), "probabilities": probs,
                            "map": data["maps"][index].tolist(), "lot": str(data["groups"][index]), "split": "test",
                            "feature_values": X[index].tolist()})
    rf = fitted["rf-spatial"].named_steps["model"]
    importance = sorted([{"feature": k, "value": float(v)} for k, v in zip(FEATURE_NAMES, rf.feature_importances_)],
                        key=lambda v: v["value"], reverse=True)
    scaler, pca = StandardScaler(), PCA(n_components=2, random_state=seed)
    train_scaled = scaler.fit_transform(X[train])
    pca.fit(train_scaled)
    projection = pca.transform(scaler.transform(X[test]))
    embedding = [{"x": float(x), "y": float(z), "label": CLASSES[int(k)]} for (x, z), k in zip(projection[:450], y[test][:450])]
    mode = data["metadata"]["mode"]
    report = {
        "schema_version": 1,
        "dataset": {"id": "wm811k", "name": "WM-811K" if mode == "real" else "Synthetic wafer patterns",
                    "mode": mode, "samples": len(y), "classes": CLASSES, "source": data["metadata"]["source"],
                    "features": len(FEATURE_NAMES), "lots": len(np.unique(data["groups"])), "metadata": data["metadata"]},
        "split": {"strategy": "Lot-disjoint 60/20/20; candidate splits balanced by label distribution only",
                  "train": len(train), "validation": len(val), "test": len(test), "seed": seed,
                  "train_lots": len(np.unique(data["groups"][train])), "validation_lots": len(np.unique(data["groups"][val])),
                  "test_lots": len(np.unique(data["groups"][test])), "group_overlap": 0},
        "best_model": best_id, "selection_metric": "validation macro-F1", "models": summaries,
        "class_distribution": [{"name": c, "count": int(np.sum(data["labels"] == c))} for c in CLASSES],
        "samples": samples, "per_class": per_class, "importance": importance,
        "importance_method": "Random Forest impurity importance (spatial baseline), not physical root causes",
        "embedding": embedding, "quality": quality,
        "limitations": ["Wafer-map morphology identifies a pattern, not a verified physical manufacturing cause.",
                        "Confidence is an uncalibrated model probability.",
                        "CNN is an optional independent training experiment; its results are included only after it is trained."]
                        + (["Synthetic teaching-data scores are not WM-811K benchmark results."] if mode != "real" else []),
        "versions": {"numpy": np.__version__, "sklearn": __import__("sklearn").__version__},
    }
    bundle = {"model": best, "feature_names": FEATURE_NAMES, "classes": CLASSES, "feature_version": FEATURE_VERSION,
              "dataset": report["dataset"], "model_id": best_id, "resize_to": 40}
    joblib.dump(bundle, output_dir / "wafer_model.joblib", compress=3)
    _save_json(output_dir / "wafer_portable.json", _export_model(best, data))
    _save_json(output_dir / "wafer_report.json", report)
    # Explicit split membership makes a claimed group split auditable.
    membership = {"train": train, "validation": val, "test": test}
    split_records = [{"id": str(data["ids"][i]), "lot": str(data["groups"][i]), "label": str(data["labels"][i]), "split": split}
                     for split, ix in membership.items() for i in ix]
    pd.DataFrame(split_records).to_csv(output_dir / "wafer_split.csv", index=False)
    return _json(report)


def predict_wafer(model_path: Path, wafer_map: Any) -> dict:
    """Load only your own trusted training artifact, never an uploaded pickle."""
    bundle = joblib.load(Path(model_path))
    a = resize_map(wafer_map, int(bundle.get("resize_to", 40)))
    features = extract_features(a)
    probs = bundle["model"].predict_proba(features[None, :])[0]
    classes = bundle["model"].named_steps["model"].classes_.astype(int)
    prediction = int(classes[np.argmax(probs)])
    return {"label": CLASSES[prediction], "confidence": float(probs.max()),
            "probabilities": {CLASSES[int(k)]: float(v) for k, v in zip(classes, probs)},
            "model": bundle["model_id"], "training_mode": bundle["dataset"]["mode"],
            "feature_values": {k: float(v) for k, v in zip(FEATURE_NAMES, features)},
            "disclaimer": "Pattern prediction; physical root cause requires linked process evidence."}
