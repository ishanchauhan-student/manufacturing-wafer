# Deploy WaferIQ with Streamlit

The entry point is **`streamlit_app.py`** at the repository root. The dashboard
runs the saved sensor, spatial Random Forest, and CNN models directly in the
Streamlit Python process. It needs no API key, separate API server, runtime URL,
or source dataset download. The CNN uses a numerical export of the trained
weights, so the default deployment does not install PyTorch.

## 1. Run the application locally

Use **Python 3.12**. Open a terminal in the extracted project or deployment
folder, where `streamlit_app.py` and `requirements.txt` are visible.

```bash
python -m venv .venv
```

Activate on macOS/Linux:

```bash
source .venv/bin/activate
```

Or activate in Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Then install, verify, and run:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
python scripts/check_streamlit_deployment.py
streamlit run streamlit_app.py
```

Open **http://localhost:8501**. Keep the terminal running. No initial training
step is required. The checker validates the required assets, dependency
versions, model loading, and any deployment manifest without starting a server.

## 2. Choose the files to put on GitHub

The **Streamlit deployment ZIP** is the smallest option. Extract it first and
put its contents at the root of a GitHub repository. Do not upload the ZIP as
the app: Community Cloud needs the Python files and their relative folders.

The full project can also be deployed. Keep its `requirements.txt` unchanged;
optional API and training dependencies have separate requirements files.
The dashboard uses saved reports and models, so `data/raw/`, `data/processed/`,
split CSVs, and the original multi-gigabyte WM-811K pickle are unnecessary for
serving it. The provided `.gitignore` excludes source datasets from git.

Required repository structure:

```text
streamlit_app.py
requirements.txt
.streamlit/
  config.toml
waferiq/
  __init__.py
  streamlit_ui.py
  streamlit_service.py
  portable_cnn.py
  sensors.py
  wafers.py
artifacts/
  sensor_report.json
  sensor_portable.json
  wafer_report.json
  wafer_model.joblib
  cnn_report.json
  cnn_portable.npz
examples/
  sensor_record.json
  sensor_record.csv
  wafer_map.json
  wafer_map.csv
scripts/
  check_streamlit_deployment.py
STREAMLIT_DEPLOY.md
```

The deploy bundle also includes README, methodology/result notes, Docker files,
the bundle builder, and a checksum manifest. Keep these for reproducibility.
Commit **all six listed model/report files**; an empty `artifacts/` folder will
not work. Only use the bundled trusted `wafer_model.joblib` or your own trusted
retraining output. Uploaded prediction inputs are JSON/CSV, never joblib/pickle.

### Recommended: use git

Create an empty repository on GitHub, then run these commands from the extracted
deployment folder. Replace the example URL with your repository URL:

```bash
git init
git add .
git commit -m "Add WaferIQ Streamlit dashboard"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/waferiq.git
git push -u origin main
```

Using git includes the hidden `.streamlit/` folder reliably. If you use the
GitHub web uploader, select extracted files and folders and ensure
`.streamlit/config.toml` is included. Every file in the generated deployment
bundle is below 25 MB. The full prepared dataset is intentionally absent from
that bundle. Do not add credentials or a `secrets.toml` file; the application
does not require any.

## 3. Deploy to Streamlit Community Cloud

1. Sign in at **https://share.streamlit.io/** and connect the GitHub repository.
2. Choose **Create app**, then choose to deploy an app from an existing GitHub repository.
3. Set the repository to your WaferIQ repository.
4. Set **Branch** to `main`.
5. Set **Main file path** to **`streamlit_app.py`**.
6. Open **Advanced settings** and select **Python 3.12**.
7. Leave **Secrets** empty and click **Deploy**.

Community Cloud installs the pinned root `requirements.txt` and runs the
entrypoint. Choose a single repository root with those files; avoid an extra
outer `waferiq/` folder above `streamlit_app.py`. If you deliberately keep a
nested app, the entrypoint must reflect that path and its dependency/config
locations must be adjusted accordingly.

After deployment, check every dashboard page, run a bundled sensor example,
and run a wafer example with both the spatial model and CNN. Your Cloud account
will provide the public `*.streamlit.app` URL. The delivered code and local
verification do not themselves create a deployment in your account.

## 4. Build or refresh the small deployment ZIP

Run this in the **full project** after saving model/report changes:

```bash
python scripts/build_streamlit_bundle.py --output ../waferiq_streamlit --zip ../waferiq_streamlit.zip
```

It validates assets and produces a folder whose contents are ready to commit,
plus a ZIP with fixed timestamps and a SHA-256 manifest. It copies only an
explicit allowlist; training data, secrets, caches, and original dataset pickles
are excluded. An individual file of 25 MB or more stops the build.

To refresh a previously generated folder and ZIP at those same paths:

```bash
python scripts/build_streamlit_bundle.py --output ../waferiq_streamlit --zip ../waferiq_streamlit.zip --replace
```

The builder only replaces a folder marked as its own generated bundle. The
checker also runs inside the extracted bundle:

```bash
python scripts/check_streamlit_deployment.py --json
```

## 5. Docker

The default image runs the same Streamlit app on port 8501:

```bash
docker build -t waferiq-streamlit .
docker run --rm -p 8501:8501 waferiq-streamlit
```

Open **http://localhost:8501**. The image uses Python 3.12, minimal dependencies,
and a health check at `/_stcore/health`. Training datasets are excluded from
the Docker build context. The container command binds to `0.0.0.0` so its
published port can be reached from the host.

## 6. Optional training and original FastAPI application

These commands apply to the **full project archive**. They are not needed for
Streamlit Community Cloud. Install classical training dependencies with:

```bash
pip install -r requirements-training.txt
python -m waferiq train sensor --export
python -m waferiq train wafer --quick --export
```

For SHAP, SMOTE, and CNN training, use `requirements-advanced.txt`. A CPU-only
PyTorch installation may be installed first:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-advanced.txt
python -m waferiq train cnn --epochs 12 --batch-size 128 --max-train-samples 18000 --export
```

The CNN training workflow refreshes its portable numerical checkpoint for
Streamlit. Rebuild the deployment ZIP after retraining.

To run the original HTML dashboard and prediction API:

```bash
pip install -r requirements-api.txt
python -m waferiq serve
```

Open **http://localhost:8000** or **http://localhost:8000/api/docs**. The original
CNN API endpoint additionally needs PyTorch. For a custom API container, derive
from the full-project image, install `requirements-api.txt` (and PyTorch if
needed), and set the command to
`python -m waferiq serve --host 0.0.0.0 --port 8000`; override the health check to
`/api/health`. The supplied default Dockerfile is the Streamlit image.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Entrypoint cannot be found | `streamlit_app.py` must be at the selected repository path; extract the ZIP first. |
| Model file missing | Commit all six listed files in `artifacts/`, including `cnn_portable.npz`. |
| Dependency build or model compatibility error | Select Python 3.12 and retain the provided pinned root `requirements.txt`. |
| Theme or upload limit differs | Commit `.streamlit/config.toml`; start Streamlit from the project root. |
| Uploaded file is rejected | Use the JSON/CSV formats in `examples/`; maximum upload size is 4 MB. |
| Manifest mismatch after intentional edits | Rebuild the deployment bundle to record the new file checksums. |
| Looking for a training dataset | Use the full project archive; serving the app requires only the trained artifacts. |

## Official deployment references

- [Community Cloud deployment and Python selection](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
- [Dependency files and their placement](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies)
- [Streamlit project configuration](https://docs.streamlit.io/develop/api-reference/configuration/config.toml)
- [GitHub file size limits](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github) (the builder's 25 MB budget is below the 25 MiB browser limit)
