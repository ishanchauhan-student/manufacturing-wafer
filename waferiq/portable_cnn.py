"""NumPy inference for the project's exact trained compact CNN.

The training code remains PyTorch. This module exports its trusted checkpoint
to numeric NPZ arrays and executes that same architecture on CPU without
importing PyTorch. No client-supplied pickle or checkpoint is loaded.
"""
from __future__ import annotations

import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from .wafers import resize_map


def export_cnn_checkpoint(checkpoint_path: str | Path, output_path: str | Path) -> dict:
    """Export a locally trained, trusted checkpoint; requires Torch only here."""
    import torch
    source, destination = Path(checkpoint_path), Path(output_path)
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    meta = {
        "schema_version": 1, "architecture": "waferiq-compact-cnn-v1",
        "size": int(checkpoint["size"]), "classes": checkpoint["classes"],
        "model_id": checkpoint.get("model_id", "compact-cnn"),
        "training_mode": checkpoint["dataset"]["mode"],
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "batch_norm_epsilon": 1e-5,
    }
    arrays = {key: tensor.detach().cpu().numpy() for key, tensor in checkpoint["state_dict"].items()}
    arrays["metadata"] = np.asarray(json.dumps(meta))
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, **arrays)
    return meta


@lru_cache(maxsize=4)
def _load(path: str, modified_ns: int, size_bytes: int) -> tuple[dict, dict[str, np.ndarray]]:
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(str(archive["metadata"].item()))
        if metadata.get("architecture") != "waferiq-compact-cnn-v1":
            raise ValueError("The CNN export has an unsupported architecture. Re-export the trained WaferIQ CNN.")
        arrays = {key: np.array(archive[key], copy=True) for key in archive.files if key != "metadata"}
    expected = {"features.0.weight": (16, 2, 3, 3), "features.3.weight": (32, 16, 3, 3),
                "features.6.weight": (48, 32, 3, 3), "classifier.2.weight": (len(metadata["classes"]), 432)}
    for key, shape in expected.items():
        if key not in arrays or arrays[key].shape != shape:
            raise ValueError(f"Invalid CNN weight shape for {key}; re-export cnn_model.pt.")
    for key, array in arrays.items():
        if array.dtype.kind not in "fiu" or not np.isfinite(array).all():
            raise ValueError(f"CNN weights must be finite numeric arrays: {key}.")
        array.setflags(write=False)
    return metadata, arrays


def load_portable_cnn(path: str | Path) -> tuple[dict, dict[str, np.ndarray]]:
    file = Path(path).resolve()
    if not file.is_file():
        raise FileNotFoundError("Missing artifacts/cnn_portable.npz. Include this file when deploying, or retrain the CNN to regenerate it.")
    stat = file.stat()
    return _load(str(file), stat.st_mtime_ns, stat.st_size)


def _conv(x: np.ndarray, weights: np.ndarray, bias: np.ndarray) -> np.ndarray:
    padded = np.pad(x, ((0, 0), (1, 1), (1, 1)), mode="constant")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(1, 2))[:, ::2, ::2]
    result = np.einsum("cxykl,ockl->oxy", windows, weights, optimize=True)
    return result + bias[:, None, None]


def _pool(x: np.ndarray) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """Exact AdaptiveAvgPool2d output-bin boundaries, including overlap."""
    h, w = x.shape[1:]
    output = np.empty((x.shape[0], 3, 3), dtype=np.float32)
    bins = []
    for y in range(3):
        y0, y1 = math.floor(y * h / 3), math.ceil((y + 1) * h / 3)
        for z in range(3):
            x0, x1 = math.floor(z * w / 3), math.ceil((z + 1) * w / 3)
            output[:, y, z] = x[:, y0:y1, x0:x1].mean(axis=(1, 2))
            bins.append((y0, y1, x0, x1))
    return output, bins


def _bilinear(x: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Bilinear interpolation with PyTorch align_corners=False coordinates."""
    h, w = shape
    yy = np.clip((np.arange(h, dtype=np.float32) + .5) * (x.shape[0] / h) - .5, 0, x.shape[0] - 1)
    xx = np.clip((np.arange(w, dtype=np.float32) + .5) * (x.shape[1] / w) - .5, 0, x.shape[1] - 1)
    y0, x0 = np.floor(yy).astype(int), np.floor(xx).astype(int)
    y1, x1 = np.minimum(y0 + 1, x.shape[0] - 1), np.minimum(x0 + 1, x.shape[1] - 1)
    wy, wx = (yy - y0).astype(np.float32), (xx - x0).astype(np.float32)
    upper = x[y0[:, None], x0[None, :]] * (1 - wx[None, :]) + x[y0[:, None], x1[None, :]] * wx[None, :]
    lower = x[y1[:, None], x0[None, :]] * (1 - wx[None, :]) + x[y1[:, None], x1[None, :]] * wx[None, :]
    return upper * (1 - wy[:, None]) + lower * wy[:, None]


def predict_portable_cnn(model_path: str | Path, wafer_map: Any, include_gradcam: bool = True) -> dict:
    metadata, arrays = load_portable_cnn(model_path)
    a = resize_map(wafer_map, metadata["size"])
    x = np.stack([a > 0, a == 2]).astype(np.float32)
    eps = np.float32(metadata["batch_norm_epsilon"])
    for conv, bn in [(0, 1), (3, 4), (6, 7)]:
        x = _conv(x, arrays[f"features.{conv}.weight"], arrays[f"features.{conv}.bias"])
        mean = arrays[f"features.{bn}.running_mean"][:, None, None]
        variance = arrays[f"features.{bn}.running_var"][:, None, None]
        weight = arrays[f"features.{bn}.weight"][:, None, None]
        bias = arrays[f"features.{bn}.bias"][:, None, None]
        x = np.maximum(((x - mean) / np.sqrt(variance + eps)) * weight + bias, np.float32(0))
    pooled, bins = _pool(x)
    logits = arrays["classifier.2.weight"] @ pooled.reshape(-1) + arrays["classifier.2.bias"]
    probabilities = np.exp(logits - logits.max())
    probabilities /= probabilities.sum()
    target = int(np.argmax(probabilities))
    result = {
        "label": metadata["classes"][target], "confidence": float(probabilities[target]),
        "probabilities": {name: float(value) for name, value in zip(metadata["classes"], probabilities)},
        "model": metadata["model_id"], "training_mode": metadata["training_mode"],
        "inference_backend": "numpy-export-of-trained-pytorch-cnn",
        "disclaimer": "Grad-CAM explains map evidence used by the CNN, not a physical root cause.",
    }
    if include_gradcam:
        # d(logit)/d(last activation) is exact for the fixed average-pool/linear
        # head. Dropout is disabled in evaluation, so no autodiff runtime is needed.
        gradient = np.zeros_like(x)
        head_weights = arrays["classifier.2.weight"][target].reshape(x.shape[0], 3, 3)
        for i, (y0, y1, x0, x1) in enumerate(bins):
            contribution = head_weights[:, i // 3, i % 3] / np.float32((y1 - y0) * (x1 - x0))
            gradient[:, y0:y1, x0:x1] += contribution[:, None, None]
        weights = gradient.mean(axis=(1, 2), keepdims=True)
        activation = np.maximum((weights * x).sum(axis=0), np.float32(0))
        cam = _bilinear(activation, a.shape)
        cam[a == 0] = 0
        if cam.max() > 0:
            cam /= cam.max()
        result["gradcam"] = cam.tolist()
    return result
