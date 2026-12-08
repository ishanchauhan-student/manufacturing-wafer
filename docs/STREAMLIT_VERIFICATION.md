# Native Streamlit verification

Verified on **8 December 2026**, using **Python 3.12.16**, **Streamlit 1.68.0**
and **Plotly 7.2.0**. The native entry point is `streamlit_app.py`.

## Results

**The full source regression suite passed all 55 tests, with zero failures,
errors or skips, in 20.357 seconds.** This includes the original API/training
checks, the new deployment inference checks, and the native Streamlit UI tests.

| Test group | Tests | Result |
|---|---:|---|
| Existing API, dataset, sensor and wafer regression checks | 30 | Passed |
| Streamlit inference service, uploads and trained-model equivalence | 15 | Passed |
| Native Streamlit AppTest behavior and entry point | 10 | Passed |
| **Total** | **55** | **Passed; zero skipped** |

The native UI suite also ran separately: **10 tests passed in 11.601 seconds**.
These are executable tests in `tests/test_streamlit_app.py` and
`tests/test_streamlit_service.py`, using the shipped trained artifacts.
No prediction scores, upload results, widget state or reports are mocked into
the UI tests.

## Native dashboard behavior checked

Every page rendered without a Streamlit exception or error message:

- **Overview:** the displayed record counts agree with the trained reports.
- **Wafer inspection:** reference-class filtering resets invalid record
  selections correctly. Changing the wafer and switching between Random Forest
  and CNN produces the corresponding live prediction, probability distribution,
  categorical map and CNN Grad-CAM.
- **Sensor intelligence:** changing the record changes the displayed score,
  actual outcome, missing-value count and explanation. Sensor search, an empty
  search result, saved SHAP and sensor sensitivity all work.
- **Feature space:** PCA selections of 1, 2 and 154 components show the correct
  retained variance. The documented fixed two-dimensional projection continues
  to work at the one-component variance selection. Train, validation and test
  filters show the correct record counts. Switching to the wafer projection and
  back works.
- **Model evaluation:** all nine sensor pipelines, all three spatial pipelines,
  and the CNN show their own saved metrics and confusion matrices. Count and
  normalized views agree with the selected report. Per-class support and recall
  are derived from the selected model. CNN training history is present.
- **Data & pipeline:** partition sizes agree with the reports and all three
  model artifacts are present.

The validation-threshold control was tested at 0 and 1. Alert counts, recall,
precision and false alerts change correctly on the **validation** records.
The sample's model decision continues to use the fixed trained threshold;
saved test metrics remain unchanged. The three report files have identical
SHA-256 hashes before and after the interaction.

## Real upload and recovery checks

The tests use Streamlit 1.68's public `AppTest.file_uploader.set_value()` API and
the actual form submit buttons. They do not bypass the uploader through hidden
session state.

Sensor checks submit a real three-record JSON batch, compare all scores with
the original saved predictions, select its third explanation, and replace the
batch with a single record. The explanation selector safely returns to record
1. A malformed three-column record produces an actionable validation message
and removes the previous result. Submitting the supplied valid CSV afterward
recovers successfully. Submitting with no file also produces a useful message.

Wafer checks submit a real JSON map, switch its inference model to CNN, and
confirm that the previous model's upload result is hidden until it is
recomputed. The CNN result includes Grad-CAM. Invalid categorical values
produce a validation message and clear the prior result. A subsequent valid
CSV submission recovers successfully.

Service checks additionally cover maximum upload size, encoding, suffix,
malformed JSON/CSV, reordered sensor headers, missing sensor values, nonfinite
numbers, booleans, all-missing rows, record-count limits, wafer shape limits,
ragged maps and invalid die categories.

## Trained-model equivalence

The lean Streamlit runtime uses the existing trained models. It does not
retrain them or substitute demonstration predictions.

| Numerical comparison | Coverage | Largest measured absolute difference |
|---|---|---:|
| Portable sensor scores versus saved XGBoost outputs | All 48 report records | `2.15e-7` |
| Spatial Random Forest probabilities versus saved outputs | All 27 report maps | `3.33e-16` |
| NumPy CNN probabilities versus the original PyTorch implementation | All 18 CNN examples | `1.79e-7` |
| NumPy Grad-CAM versus the original PyTorch implementation | All 18 CNN examples | `8.94e-7` |

CNN predicted classes agree in every tested example. All saved CNN Grad-CAM
maps are also checked for finite values and numerical agreement. Sensor
sensitivity values are independently checked by replacing the named sensor
with its training median and recomputing the score.

## Clean deployment environment

A fresh virtual environment was created with **only the root
`requirements.txt` installed**, including its normal transitive dependencies.
It did not inherit the development environment's packages.

The following checks passed in that environment against an extracted small
deployment bundle:

- `pip check`: no broken requirements.
- The deployment checker validated all **19 required application assets** and
  all **8 pinned direct dependency versions**, including the bundle manifest.
- AppTest rendered all six pages, then exercised CNN wafer inference and CNN
  evaluation, without exceptions.
- Live inference on the supplied examples produced a sensor score of
  `0.41880116480038976`, a Random Forest `Donut` prediction, and a CNN `Donut`
  prediction with a `40 × 40` Grad-CAM.
- `torch`, `xgboost`, `shap` and `fastapi` were absent from the clean runtime.
  A separate subprocess test also checks that the three model inference paths
  do not import the training libraries.

An actual headless Streamlit server was then started in the clean environment
with `streamlit run streamlit_app.py`. HTTP requests to `/_stcore/health`
returned **200** with body **`ok`**, and `/` returned **200** with the expected
Streamlit HTML shell (7,863 bytes). The server was terminated cleanly after the
check. These HTTP checks establish server startup and routing; the AppTest
checks above establish application execution and interactions.

The absolute entry-point path was also executed from an unrelated temporary
working directory. Overview, wafer and sensor pages loaded their models and
example files successfully. The application's working directory remained
unchanged. A deliberately missing artifact directory rendered an explanatory
startup error and deployment instructions instead of an uncaught exception.

## Reproduce the checks

Use Python 3.12 and the **full source project** for the test files. The small
deployment bundle intentionally contains only the files needed to serve the
application and its deployment documentation.

For the native application and service tests:

```bash
python -m pip install -r requirements.txt
python scripts/check_streamlit_deployment.py
python -m unittest discover -s tests -p 'test_streamlit_*.py' -v
```

Without the optional training runtime, the original-PyTorch cross-check skips
itself. The other checks, including the CNN's agreement with its saved reports,
still execute. The recorded 55-test result above included PyTorch, so no test
was skipped in that full development run.

For the complete API, training and UI regression suite in a development
environment:

```bash
python -m pip install -r requirements-api.txt -r requirements-advanced.txt
python -m unittest discover -s tests -v
```

These optional development dependencies are unnecessary for Streamlit serving.
Launch the native app with:

```bash
streamlit run streamlit_app.py
```

## Scope of this verification

AppTest executes the actual Streamlit script and validates its rendered
elements, chart data and widget interactions. It does not measure CSS rendering,
browser performance, concurrent-user capacity or the availability of an external
hosting service. Native browser screenshots and mobile visual inspection were
not completed in this environment; no such verification is claimed.

The delivered configuration is prepared for Streamlit Community Cloud with
`streamlit_app.py` as the main file and Python 3.12. These local verification
results do **not** mean that an application was published in the user's
Streamlit account. Follow `STREAMLIT_DEPLOY.md` to create that deployment.

The software checks establish functional behavior and numerical consistency.
They do not improve the held-out model metrics or establish physical
manufacturing root causes; the limitations described in the dashboard and
`docs/METHODOLOGY.md` still apply.
