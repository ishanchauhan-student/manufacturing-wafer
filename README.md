# WaferIQ — Streamlit dashboard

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
