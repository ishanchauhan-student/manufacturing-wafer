"""Validated, cached model services for the native Streamlit application.

Imports are limited to the classical runtime. Torch/SHAP/XGBoost are not needed
to serve the trained models; they remain available for the original trainers.
"""
from __future__ import annotations

import csv
import io
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from .portable_cnn import predict_portable_cnn
from .sensors import FEATURE_NAMES, predict_portable_sensor
from .wafers import CLASSES, FEATURE_NAMES as WAFER_FEATURES, extract_features, resize_map, validate_map

MAX_UPLOAD_BYTES = 4 * 1024 * 1024


def _signature(path: Path) -> tuple[str, int, int]:
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Required artifact is missing: {path.name}. Include the complete artifacts folder when deploying.")
    stat = path.stat()
    return str(path), stat.st_mtime_ns, stat.st_size


@lru_cache(maxsize=12)
def _json_file(path: str, modified_ns: int, size: int) -> dict:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {Path(path).name}.")
    return value


@lru_cache(maxsize=3)
def _wafer_bundle(path: str, modified_ns: int, size: int) -> dict:
    # Only the app's own fixed artifact path reaches this loader. Uploaded files
    # are parsed as numeric JSON/CSV and can never become model artifacts.
    return joblib.load(path)


def load_reports(artifact_dir: Path) -> dict:
    return {task: _json_file(*_signature(Path(artifact_dir) / f"{task}_report.json"))
            for task in ("sensor", "wafer", "cnn")}


def model_status(artifact_dir: Path) -> dict[str, bool]:
    root = Path(artifact_dir)
    return {"sensor": (root / "sensor_portable.json").is_file(),
            "spatial": (root / "wafer_model.joblib").is_file(),
            "cnn": (root / "cnn_portable.npz").is_file()}


def validate_sensor_rows(rows: Any) -> list[list[float | None]]:
    if not isinstance(rows, list) or not 1 <= len(rows) <= 100:
        raise ValueError("Provide 1–100 sensor records.")
    output = []
    for i, row in enumerate(rows):
        if not isinstance(row, list) or len(row) != 590:
            raise ValueError(f"Record {i + 1} must contain exactly 590 values, ordered sensor_000 through sensor_589.")
        clean = []
        for value in row:
            if value is None:
                clean.append(None)
            elif isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
                raise ValueError("Sensor readings must be finite numbers or null; booleans, strings, NaN and infinity are invalid JSON readings.")
            else:
                clean.append(float(value))
        if all(v is None for v in clean):
            raise ValueError(f"Record {i + 1} has no measured sensors.")
        output.append(clean)
    return output


def _text(data: bytes) -> str:
    if not isinstance(data, bytes) or not data:
        raise ValueError("Choose a non-empty JSON or CSV file.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError("Files must be 4 MiB or smaller.")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("Save the file as UTF-8 JSON or CSV; binary files are not supported.") from exc


def _json_payload(text: str):
    try:
        return json.loads(text, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"Non-finite JSON value {value} is not permitted; use null for missing sensors.")))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON at line {exc.lineno}. Use numeric rows or a map object.") from exc


def _csv_records(text: str) -> list[list[str]]:
    try:
        # A blank line is harmless; an all-missing record must still be validated.
        return [row for row in csv.reader(io.StringIO(text), strict=True) if row]
    except csv.Error as exc:
        raise ValueError("Invalid CSV quoting. Export the file again with comma-separated numeric values.") from exc


def parse_sensor_upload(data: bytes, filename: str) -> list[list[float | None]]:
    text = _text(data)
    suffix = Path(filename).suffix.lower()
    if suffix == ".json":
        payload = _json_payload(text)
        rows = payload.get("rows", payload.get("values")) if isinstance(payload, dict) else payload
        if isinstance(rows, list) and rows and not isinstance(rows[0], list):
            rows = [rows]
    elif suffix == ".csv":
        raw = _csv_records(text)
        if raw and raw[0] == FEATURE_NAMES:
            raw = raw[1:]
        rows = []
        for row in raw:
            clean = []
            for field in row:
                field = field.strip()
                if field.lower() in ("", "null", "nan"):
                    clean.append(None)
                else:
                    try:
                        clean.append(float(field))
                    except ValueError as exc:
                        raise ValueError("CSV must contain numeric sensor values. An optional header must be exactly sensor_000 through sensor_589 in order.") from exc
            rows.append(clean)
    else:
        raise ValueError("Upload a .json or .csv sensor file.")
    return validate_sensor_rows(rows)


def validate_uploaded_map(wafer_map: Any) -> np.ndarray:
    try:
        values = np.asarray(wafer_map, dtype=object)
    except (ValueError, TypeError) as exc:
        raise ValueError("Wafer map must be a rectangular 2D array.") from exc
    if values.ndim != 2 or min(values.shape) < 5 or max(values.shape) > 256:
        raise ValueError("Uploaded wafer maps must be rectangular, with 5–256 cells per side.")
    # Inspect before numeric coercion: a boolean in a mixed integer list is also invalid.
    if any(isinstance(v, (bool, np.bool_)) for v in values.flat):
        raise ValueError("Wafer categories must be integers 0, 1 or 2, not booleans.")
    return validate_map(wafer_map)


def parse_wafer_upload(data: bytes, filename: str) -> np.ndarray:
    text = _text(data)
    suffix = Path(filename).suffix.lower()
    if suffix == ".json":
        payload = _json_payload(text)
        matrix = payload.get("map") if isinstance(payload, dict) else payload
    elif suffix == ".csv":
        rows = _csv_records(text)
        matrix = []
        for row in rows:
            try:
                matrix.append([int(v.strip()) if v.strip() in ("0", "1", "2") else float(v.strip()) for v in row])
            except ValueError as exc:
                raise ValueError("Wafer CSV must contain only 0, 1 and 2 without a header or missing cells.") from exc
    else:
        raise ValueError("Upload a .json or .csv wafer file.")
    return validate_uploaded_map(matrix)


def predict_sensor_rows(rows: Any, artifact_dir: Path) -> dict:
    clean = validate_sensor_rows(rows)
    root = Path(artifact_dir)
    model = _json_file(*_signature(root / "sensor_portable.json"))
    report = _json_file(*_signature(root / "sensor_report.json"))
    scores = predict_portable_sensor(model, clean)
    results = []
    for row, score in zip(clean, scores):
        candidates = model.get("candidate_indices", [])
        changed = [row.copy() for _ in candidates]
        for copy, feature in zip(changed, candidates):
            copy[feature] = model["raw_medians"][feature]
        replaced = predict_portable_sensor(model, changed) if changed else []
        explanation = [{"feature": model["feature_names"][index], "value": row[index],
                        "baseline": model["raw_medians"][index], "contribution": float(score - replacement),
                        "method": "median_replacement"}
                       for index, replacement in zip(candidates, replaced)]
        explanation.sort(key=lambda item: abs(item["contribution"]), reverse=True)
        results.append({"score": float(score), "prediction": int(score >= model["threshold"]),
                        "explanation": explanation[:10]})
    return {"model": report["best_model"], "threshold": float(model["threshold"]),
            "source_mode": model["mode"], "explanation_method": "median_replacement",
            "predictions": results}


def predict_wafer_map(wafer_map: Any, artifact_dir: Path, model_kind: str = "spatial") -> dict:
    a = validate_uploaded_map(wafer_map)
    root = Path(artifact_dir)
    if model_kind == "cnn":
        return predict_portable_cnn(root / "cnn_portable.npz", a)
    if model_kind != "spatial":
        raise ValueError("Choose the spatial or cnn wafer model.")
    bundle = _wafer_bundle(*_signature(root / "wafer_model.joblib"))
    normal = resize_map(a, int(bundle.get("resize_to", 40)))
    features = extract_features(normal)
    probabilities = bundle["model"].predict_proba(features[None, :])[0]
    classes = bundle["model"].named_steps["model"].classes_.astype(int)
    prediction = int(classes[np.argmax(probabilities)])
    return {"label": CLASSES[prediction], "confidence": float(probabilities.max()),
            "probabilities": {CLASSES[int(k)]: float(v) for k, v in zip(classes, probabilities)},
            "model": bundle["model_id"], "training_mode": bundle["dataset"]["mode"],
            "feature_values": {name: float(value) for name, value in zip(WAFER_FEATURES, features)},
            "disclaimer": "Pattern prediction; physical root cause requires linked process evidence."}
