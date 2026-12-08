#!/usr/bin/env python3
"""Build a deterministic, self-contained Streamlit deployment folder and ZIP.

Only an explicit allowlist is copied. Training data, secret files, original
pickles, caches, and optional training checkpoints cannot enter the archive.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

from check_streamlit_deployment import MAX_FILE_BYTES, RUNTIME_FILES, file_fact, inspect_tree, required_versions

SUPPORT_FILES = (
    "STREAMLIT_DEPLOY.md", "Dockerfile", ".dockerignore", ".gitignore",
    "examples/README.md",
    "scripts/check_streamlit_deployment.py", "scripts/build_streamlit_bundle.py",
    "docs/METHODOLOGY.md", "docs/DATASETS.md", "docs/PROJECT_GUIDE.md",
    "docs/SENSOR_RESULTS.md", "docs/WAFER_RESULTS.md",
)
OPTIONAL_FILES = ("docs/STREAMLIT_VERIFICATION.md",)
README = """# WaferIQ — Streamlit dashboard

Semiconductor failure prediction, wafer pattern recognition, dimensionality
reduction, and evidence for root-cause investigation.

This deployment bundle includes the native Streamlit app, all trained inference
artifacts, measured evaluation reports, and example inputs. It runs without
initial training, source dataset downloads, API keys, or a separate backend.

## Start locally

Use Python 3.12 in a virtual environment, then run from this folder:

```bash
pip install -r requirements.txt
python scripts/check_streamlit_deployment.py
streamlit run streamlit_app.py
```

Open http://localhost:8501. See [STREAMLIT_DEPLOY.md](STREAMLIT_DEPLOY.md) for
the complete local, Docker, and Streamlit Community Cloud instructions.

## Streamlit Community Cloud

Upload the extracted contents of this folder to a GitHub repository. Keep
`.streamlit/config.toml`, `waferiq/`, `artifacts/`, and `examples/`. Select
branch `main`, app path `streamlit_app.py`, and Python **3.12**. Leave Secrets
empty. Upload extracted files, not the ZIP as a single repository file.

## What this bundle contains

- Native Streamlit pages with Plotly charts and live sensor, Random Forest,
  and CNN predictions, including CNN Grad-CAM.
- The same trained model weights and real-data evaluation reports as the full
  project. CNN inference uses a NumPy export; PyTorch is needed only to retrain.
- `BUNDLE_MANIFEST.json`, with SHA-256 checksums and exact runtime versions.
- Methodology, dataset attribution, and measured result notes in `docs/`.

The separate full project archive contains prepared datasets, training code,
the original FastAPI application, and the full test suite. This small deployment
bundle is for running the trained dashboard. Explanations describe prediction
behavior; confirming a physical manufacturing root cause needs process evidence.
"""


def build(source: Path, output: Path, archive: Path, *, replace: bool = False) -> dict:
    source, output, archive = source.resolve(), output.resolve(), archive.resolve()
    if source == output or source.is_relative_to(output):
        raise ValueError("Output must not replace the source tree or one of its parents")
    if archive.is_relative_to(output):
        raise ValueError("The ZIP path must be outside the deployment output folder")
    if output.exists():
        marker = output / "BUNDLE_MANIFEST.json"
        if not replace or not marker.is_file():
            raise FileExistsError("Output already exists; use a new path or --replace for a previous generated bundle")
        if json.loads(marker.read_text(encoding="utf-8")).get("kind") != "waferiq-streamlit":
            raise ValueError("Refusing to replace a directory that is not a generated WaferIQ bundle")
    if archive.exists() and not replace:
        raise FileExistsError("ZIP already exists; use a new path or --replace")
    if archive.suffix.lower() != ".zip":
        raise ValueError("Archive output must end in .zip")

    initial = inspect_tree(source, check_installed=False)
    if not initial["ok"]:
        raise ValueError("Source is not deployable: " + "; ".join(initial["errors"]))
    files = sorted(set(RUNTIME_FILES + SUPPORT_FILES + tuple(
        name for name in OPTIONAL_FILES if (source / name).is_file())))
    output.parent.mkdir(parents=True, exist_ok=True)
    archive.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".waferiq-streamlit-", dir=output.parent))
    zip_temp = None
    try:
        for relative in files:
            original = source / relative
            if not original.is_file() or original.is_symlink():
                raise ValueError(f"Missing or unsafe deployment support file: {relative}")
            if original.stat().st_size >= MAX_FILE_BYTES:
                raise ValueError(f"File exceeds GitHub web upload budget: {relative}")
            target = staging / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, target)
        (staging / "README.md").write_text(README, encoding="utf-8")
        manifest = {
            "kind": "waferiq-streamlit", "schema_version": 1,
            "entrypoint": "streamlit_app.py", "python": "3.12",
            "runtime_dependencies": required_versions(staging),
            "files": {name: file_fact(staging / name) for name in sorted(files + ["README.md"])},
        }
        (staging / "BUNDLE_MANIFEST.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        checked = inspect_tree(staging, check_installed=False)
        if not checked["ok"]:
            raise ValueError("Staged bundle failed validation: " + "; ".join(checked["errors"]))
        with tempfile.NamedTemporaryFile(prefix=".waferiq-", suffix=".zip", dir=archive.parent, delete=False) as temp:
            zip_temp = Path(temp.name)
        with zipfile.ZipFile(zip_temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as handle:
            for path in sorted(p for p in staging.rglob("*") if p.is_file()):
                name = path.relative_to(staging).as_posix()
                info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                handle.writestr(info, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
        if output.exists():
            shutil.rmtree(output)
        staging.rename(output)
        zip_temp.replace(archive)
        return {"output": str(output), "archive": str(archive),
                "files": len(manifest["files"]) + 1,
                "uncompressed_bytes": sum(p.stat().st_size for p in output.rglob("*") if p.is_file()),
                "archive_bytes": archive.stat().st_size,
                "sha256": file_fact(archive)["sha256"]}
    finally:
        if staging.exists():
            shutil.rmtree(staging)
        if zip_temp is not None and zip_temp.exists():
            zip_temp.unlink()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, help="Deployment folder (default: source/streamlit_bundle)")
    parser.add_argument("--zip", dest="archive", type=Path, help="ZIP path (default: alongside output)")
    parser.add_argument("--replace", action="store_true", help="Replace only a previously generated bundle and ZIP")
    args = parser.parse_args()
    output = args.output or args.source / "streamlit_bundle"
    archive = args.archive or output.with_suffix(".zip")
    try:
        result = build(args.source, output, archive, replace=args.replace)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Build failed: {exc}\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
