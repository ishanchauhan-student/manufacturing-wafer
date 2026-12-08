#!/usr/bin/env python3
"""Validate a WaferIQ Streamlit source tree without starting a server.

Run this only on the project/bundle you trust: the fixed local Random Forest
artifact is a Python joblib file. User uploads never reach that loader.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import importlib.metadata
import json
from pathlib import Path
import re
import sys
import tomllib

MAX_FILE_BYTES = 25_000_000
RUNTIME_FILES = (
    "streamlit_app.py",
    "requirements.txt",
    ".streamlit/config.toml",
    "waferiq/__init__.py",
    "waferiq/streamlit_ui.py",
    "waferiq/streamlit_service.py",
    "waferiq/portable_cnn.py",
    "waferiq/sensors.py",
    "waferiq/wafers.py",
    "artifacts/sensor_report.json",
    "artifacts/sensor_portable.json",
    "artifacts/wafer_report.json",
    "artifacts/wafer_model.joblib",
    "artifacts/cnn_report.json",
    "artifacts/cnn_portable.npz",
    "examples/sensor_record.json",
    "examples/sensor_record.csv",
    "examples/wafer_map.json",
    "examples/wafer_map.csv",
)


def file_fact(path: Path) -> dict:
    return {"bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def required_versions(root: Path) -> dict[str, str]:
    pins = {}
    for line in (root / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        match = re.fullmatch(r"([A-Za-z0-9_.-]+)==([A-Za-z0-9_.+-]+)", line)
        if not match:
            raise ValueError(f"Runtime dependencies must be exact pins: {line}")
        pins[match[1]] = match[2]
    forbidden = {"torch", "xgboost", "shap", "fastapi", "uvicorn"}
    if forbidden.intersection(name.lower() for name in pins):
        raise ValueError("requirements.txt contains an optional API/training dependency")
    expected = {"streamlit", "plotly", "numpy", "pandas", "scipy", "scikit-learn", "joblib", "pillow"}
    if {name.lower() for name in pins} != expected:
        raise ValueError("requirements.txt must declare the eight required Streamlit runtime packages")
    return pins


def inspect_tree(root: Path, *, check_installed: bool = True) -> dict:
    root = root.resolve()
    errors, warnings = [], []
    facts, installed = {}, {}
    for relative in RUNTIME_FILES:
        path = root / relative
        if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(root):
            errors.append(f"Missing or unsafe required file: {relative}")
            continue
        info = file_fact(path)
        facts[relative] = info
        if not 0 < info["bytes"] < MAX_FILE_BYTES:
            errors.append(f"File must be nonempty and below 25 MB: {relative}")
        try:
            if path.suffix == ".py":
                ast.parse(path.read_text(encoding="utf-8"), filename=relative)
            elif path.suffix == ".json":
                json.loads(path.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeError, ValueError) as exc:
            errors.append(f"Invalid {relative}: {exc}")

    try:
        pins = required_versions(root)
    except (OSError, ValueError) as exc:
        pins = {}
        errors.append(str(exc))

    try:
        config = tomllib.loads((root / ".streamlit/config.toml").read_text(encoding="utf-8"))
        server = config.get("server", {})
        for key in ("headless", "enableCORS", "enableXsrfProtection"):
            if server.get(key) is not True:
                errors.append(f"Streamlit configuration must enable server.{key}")
        if server.get("maxUploadSize") != 4:
            errors.append("Streamlit server.maxUploadSize must be 4 MB")
        if config.get("theme", {}).get("base") != "dark":
            errors.append("Streamlit theme.base must be dark")
    except (OSError, ValueError) as exc:
        errors.append(f"Invalid Streamlit configuration: {exc}")

    manifest_path = root / "BUNDLE_MANIFEST.json"
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest.get("kind") != "waferiq-streamlit" or manifest.get("schema_version") != 1:
                raise ValueError("Unsupported deployment manifest")
            for relative, expected in manifest["files"].items():
                path = root / relative
                if not path.resolve().is_relative_to(root) or path.is_symlink():
                    raise ValueError(f"Unsafe manifest path: {relative}")
                if not path.is_file() or file_fact(path) != expected:
                    errors.append(f"Manifest checksum mismatch: {relative}")
                elif path.stat().st_size >= MAX_FILE_BYTES:
                    errors.append(f"Bundle file is at least 25 MB: {relative}")
            if not set(RUNTIME_FILES).issubset(manifest["files"]):
                errors.append("Manifest omits required runtime files")
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append(f"Invalid deployment manifest: {exc}")

    if check_installed and not errors:
        if sys.version_info[:2] != (3, 12):
            warnings.append("Python 3.12 is the verified deployment target; select 3.12 in Community Cloud")
        for name, expected in pins.items():
            try:
                installed[name] = importlib.metadata.version(name)
                if installed[name] != expected:
                    errors.append(f"{name}: installed {installed[name]}, expected {expected}")
            except importlib.metadata.PackageNotFoundError:
                errors.append(f"Missing dependency: {name}=={expected}")
        if not errors:
            sys.path.insert(0, str(root))
            before = set(sys.modules)
            try:
                for module in ("streamlit", "plotly", "waferiq.sensors", "waferiq.wafers",
                               "waferiq.portable_cnn", "waferiq.streamlit_service", "waferiq.streamlit_ui"):
                    importlib.import_module(module)
                from waferiq.portable_cnn import load_portable_cnn
                from waferiq.streamlit_service import load_reports, model_status
                import joblib

                reports = load_reports(root / "artifacts")
                if not all(isinstance(reports.get(key), dict) and reports[key]
                           for key in ("sensor", "wafer", "cnn")):
                    errors.append("One or more model reports are empty")
                if not all(model_status(root / "artifacts").values()):
                    errors.append("One or more inference artifacts are unavailable")
                bundle = joblib.load(root / "artifacts/wafer_model.joblib")
                if not isinstance(bundle, dict) or not hasattr(bundle.get("model"), "predict_proba"):
                    errors.append("Random Forest artifact has no probability predictor")
                metadata, _ = load_portable_cnn(root / "artifacts/cnn_portable.npz")
                if len(metadata.get("classes", [])) != 9:
                    errors.append("CNN artifact must declare nine wafer classes")
                newly_loaded = {name.split(".")[0] for name in set(sys.modules) - before}
                heavy = newly_loaded & {"torch", "xgboost", "shap", "fastapi"}
                if heavy:
                    errors.append(f"Runtime imports optional dependencies: {', '.join(sorted(heavy))}")
            except Exception as exc:
                errors.append(f"Runtime/model check failed: {type(exc).__name__}: {exc}")
            finally:
                sys.path.remove(str(root))

    return {"ok": not errors, "root": str(root), "required_files": len(RUNTIME_FILES),
            "runtime_file_bytes": sum(item["bytes"] for item in facts.values()),
            "python": sys.version.split()[0], "installed": installed,
            "errors": errors, "warnings": warnings}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--files-only", action="store_true", help="Skip imports and installed-version checks")
    parser.add_argument("--json", action="store_true", help="Print a machine-readable result")
    args = parser.parse_args()
    result = inspect_tree(args.root, check_installed=not args.files_only)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print("PASS: Streamlit deployment checks" if result["ok"] else "FAIL: Streamlit deployment checks")
        print(f"Required files: {result['required_files']}; runtime assets: {result['runtime_file_bytes'] / 1e6:.2f} MB")
        for message in result["errors"]:
            print(f"ERROR: {message}")
        for message in result["warnings"]:
            print(f"NOTE: {message}")
        if result["ok"]:
            print("Run: streamlit run streamlit_app.py")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
