"""Native Streamlit dashboard, backed by the shipped trained model artifacts.

Charts, reports and sample records are local; uploads are processed in the
current Streamlit session. No external API, retraining or dataset download is
required to start this application.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from .streamlit_service import (
    load_reports, model_status, parse_sensor_upload, parse_wafer_upload,
    predict_sensor_rows, predict_wafer_map,
)
from .wafers import CLASSES, resize_map

PAGES = ["Overview", "Wafer inspection", "Sensor intelligence", "Feature space",
         "Model evaluation", "Data & pipeline"]
TEAL, CORAL, BLUE, MUTED = "#61e1cb", "#f28c85", "#78adff", "#8c9caf"
PALETTE = [TEAL, CORAL, BLUE, "#e8bf76", "#ad9bed", "#e88ab4", "#82c982", "#c5d573", "#b2c3d9"]


def _style() -> None:
    st.markdown("""<style>
      .stApp {background:#0b111a; color:#eef3f8;}
      [data-testid="stSidebar"] {background:#101925; border-right:1px solid #203044;}
      .block-container {max-width:1440px; padding-top:2.6rem; padding-bottom:3rem;}
      h1,h2,h3 {letter-spacing:-.035em;}
      h1 {font-size:2.5rem!important; font-weight:650!important;}
      h3 {font-size:1.12rem!important;}
      [data-testid="stMetric"] {background:#111b27; border:1px solid #243345;
        border-radius:12px; padding:18px 20px; min-height:108px;}
      [data-testid="stMetricValue"] {font-size:1.85rem; font-weight:600;}
      [data-testid="stMetricLabel"] {color:#9daec0;}
      [data-testid="stVerticalBlockBorderWrapper"] > div {border-radius:14px;}
      .eyebrow {font-size:.7rem; letter-spacing:.18em; color:#61e1cb;
        font-weight:650; margin-bottom:.4rem;}
      .brand {font-size:1.65rem; letter-spacing:-.06em; font-weight:750; margin-top:.2rem;}
      .brand span {color:#61e1cb;}
      .brand-sub {color:#8c9caf; font-size:.8rem; margin-bottom:1.8rem;}
      .hero {background:linear-gradient(110deg,#152c33,#121e2d 75%);
        border:1px solid #294349; border-radius:16px; padding:24px 28px; margin-bottom:1.4rem;}
      .hero h2 {font-size:1.65rem; margin:.2rem 0 .6rem; padding:0;}
      .hero p {color:#bac9d5; max-width:820px; margin:0; line-height:1.65;}
      .tag {display:inline-block; border:1px solid #38645e; border-radius:30px;
        padding:3px 10px; font-size:.65rem; letter-spacing:.1em; color:#8aead8; margin-bottom:12px;}
      .small-note {color:#8c9caf; font-size:.8rem; line-height:1.6;}
      [data-testid="stCaptionContainer"] {color:#94a8ba;}
      [data-testid="stSidebar"] hr {border-color:#263546;}
      @media(max-width:700px) {
        .block-container {padding-top:1.4rem; padding-left:1rem; padding-right:1rem;}
        h1 {font-size:1.9rem!important;} .hero {padding:20px;} }
    </style>""", unsafe_allow_html=True)


def _heading(title: str, subtitle: str, eyebrow: str = "WAFERIQ / MANUFACTURING INTELLIGENCE") -> None:
    st.markdown(f'<div class="eyebrow">{eyebrow}</div>', unsafe_allow_html=True)
    st.title(title)
    st.caption(subtitle)
    st.write("")


def _fig(fig: go.Figure, height: int = 340) -> go.Figure:
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(family="sans-serif", color="#b9cad9", size=12),
                      height=height, margin=dict(l=12, r=12, t=16, b=28),
                      colorway=PALETTE, legend=dict(orientation="h", y=1.1, x=0),
                      hoverlabel=dict(bgcolor="#1a293a"))
    fig.update_xaxes(gridcolor="#223043", zerolinecolor="#314257")
    fig.update_yaxes(gridcolor="#223043", zerolinecolor="#314257")
    return fig


def _plot(fig: go.Figure, key: str, height: int = 340) -> None:
    st.plotly_chart(_fig(fig, height), width="stretch", theme=None, key=key,
                    config={"displaylogo": False, "responsive": True, "scrollZoom": False,
                            "modeBarButtonsToRemove": ["lasso2d", "select2d"]})


def _metrics(items: list[tuple[str, str, str | None]]) -> None:
    for col, (label, value, help_text) in zip(st.columns(len(items)), items):
        col.metric(label, value, help=help_text)


def _download_json(label: str, data: dict, name: str, key: str) -> None:
    st.download_button(label, json.dumps(data, indent=2, allow_nan=False), name,
                       "application/json", key=key, on_click="ignore")


def _wafer_figure(matrix, heatmap=None) -> go.Figure:
    a = np.asarray(matrix)
    names = np.array(["Outside wafer", "Pass die", "Fail die"])[a.astype(int)]
    fig = go.Figure(go.Heatmap(z=a, zmin=0, zmax=2, showscale=False, xgap=1, ygap=1,
        colorscale=[[0, "#0b111a"], [.2499, "#0b111a"], [.25, "#3a706d"],
                    [.7499, "#3a706d"], [.75, CORAL], [1, CORAL]],
        text=names, hovertemplate="Row %{y} · column %{x}<br>%{text}<extra></extra>"))
    if heatmap is not None:
        heat = np.asarray(heatmap, dtype=float)
        heat[a == 0] = np.nan
        fig.add_trace(go.Heatmap(z=heat, zmin=0, zmax=1,
            colorscale=[[0, "rgba(15,25,40,0)"], [.4, "rgba(249,175,88,.6)"], [1, "rgba(255,68,76,.95)"]],
            showscale=True, colorbar=dict(title="Grad-CAM", thickness=10, len=.65),
            hovertemplate="Grad-CAM %{z:.3f}<extra></extra>"))
    fig.update_xaxes(visible=False, constrain="domain")
    fig.update_yaxes(visible=False, autorange="reversed", scaleanchor="x", scaleratio=1)
    return fig


def _probability_figure(probabilities: dict) -> go.Figure:
    pairs = sorted(probabilities.items(), key=lambda item: item[1])
    fig = go.Figure(go.Bar(x=[p[1] for p in pairs], y=[p[0] for p in pairs], orientation="h",
        marker_color=[TEAL if p == max(probabilities.values()) else "#35576b" for _, p in pairs],
        text=[f"{p:.1%}" for _, p in pairs], textposition="outside",
        hovertemplate="%{y}: %{x:.2%}<extra></extra>"))
    fig.update_xaxes(range=[0, 1.13], tickformat=".0%", title="Model probability")
    fig.update_yaxes(showgrid=False)
    return fig


def _contribution_figure(items: list[dict], field: str = "contribution", unit: str = "Contribution") -> go.Figure:
    items = sorted(items, key=lambda item: abs(item[field]))[-12:]
    fig = go.Figure(go.Bar(x=[v[field] for v in items], y=[v["feature"] for v in items],
        orientation="h", marker_color=[CORAL if v[field] > 0 else TEAL for v in items],
        hovertemplate="%{y}<br>%{x:.4f}<extra></extra>"))
    fig.update_xaxes(title=unit)
    fig.update_yaxes(showgrid=False)
    return fig


def _selected(report: dict) -> dict:
    return next(m for m in report["models"] if m["id"] == report["best_model"])


def _overview(reports: dict) -> None:
    s, w, c = reports["sensor"], reports["wafer"], reports["cnn"]
    _heading("From defect to insight.", "Explore wafer patterns, investigate sensor signals, and measure what the models can actually detect.")
    st.markdown("""<div class="hero"><div class="tag">REAL DATA · TRAINED MODELS · REPRODUCIBLE RESULTS</div>
      <h2>A clearer view of manufacturing quality.</h2>
      <p>Connect spatial defect inspection with process-sensor analysis. Inspect real held-out wafers,
      run new predictions, and follow the evidence behind each model decision.</p></div>""", unsafe_allow_html=True)
    _metrics([
        ("Wafer maps modeled", f'{w["dataset"]["samples"]:,}', "Labeled maps after malformed records, duplicates and conflicts are removed."),
        ("Process records", f'{s["dataset"]["samples"]:,}', "Complete UCI SECOM dataset; 104 failed observations."),
        ("Wafer macro F1", f'{_selected(w)["test"]["macro_f1"]:.3f}', "Random Forest, 34,186 lot-disjoint holdout wafers; equal weight for each class."),
        ("Sensor average precision", f'{_selected(s)["test"]["average_precision"]:.3f}', "XGBoost holdout result; failure prevalence is approximately 0.067."),
    ])
    st.write("")
    left, right = st.columns([1.05, 1.6])
    with left, st.container(border=True):
        st.subheader("A wafer under the lens")
        sample = next(x for x in w["samples"] if x["label"] == "Center")
        _plot(_wafer_figure(sample["map"]), "overview_map", 310)
        st.caption(f'{sample["id"]} · {sample["lot"]} · test split · recorded label: {sample["label"]}')
        st.caption("Teal: pass die  •  Coral: fail die  •  Dark: outside wafer")
    with right, st.container(border=True):
        st.subheader("Nine patterns. Uneven representation.")
        counts = w["class_distribution"]
        fig = go.Figure(go.Bar(x=[v["name"] for v in counts], y=[v["count"] for v in counts],
            marker_color=PALETTE, text=[f'{v["count"]:,}' for v in counts], textposition="outside",
            hovertemplate="%{x}<br>%{y:,} wafers<extra></extra>"))
        fig.update_yaxes(type="log", title="Maps · logarithmic scale")
        _plot(fig, "overview_distribution", 310)
        st.caption("Class imbalance makes macro F1 and class recall more informative than accuracy alone.")
    st.write("")
    a, b, ccol = st.columns(3)
    with a, st.container(border=True):
        st.subheader("01 / Inspect")
        st.write("Classify wafer maps with the Random Forest or compact CNN. Compare the recorded label, prediction and Grad-CAM map.")
    with b, st.container(border=True):
        st.subheader("02 / Investigate")
        st.write("Rank sensor signals using saved SHAP explanations and live median-replacement sensitivity. Keep hypotheses tied to evidence.")
    with ccol, st.container(border=True):
        st.subheader("03 / Reduce & evaluate")
        st.write("Explore PCA, compare reduced feature pipelines, and inspect fixed holdout results with full confusion matrices.")
    st.info("Research scope: SECOM sensors and WM-811K maps are separate datasets without matching wafer IDs. The app supports root-cause investigation; it cannot establish a physical cause or combine these records into one production history.")


INVESTIGATIONS = {
    "none": "Review threshold choice and subtle local defects. A 'none' pattern label does not guarantee that every die passes.",
    "Center": "Compare radial process uniformity and center-versus-edge metrology across tools, chambers and lots.",
    "Donut": "Check whether ring-shaped variation repeats across lots, then compare radial metrology and recipe history.",
    "Edge-Loc": "Compare edge position and orientation across wafers, together with handling and chamber records.",
    "Edge-Ring": "Review edge exclusion, radial metrology and chamber-condition history for the affected lots.",
    "Loc": "Compare local clusters with inspection images, contamination records and within-lot repeatability.",
    "Random": "Check defect-type inspection results and contamination or tool-event records for corroborating evidence.",
    "Scratch": "Inspect images for linear damage and correlate the affected lots with handling and equipment-event records.",
    "Near-full": "Verify measurement integrity and review recipe excursions or tool events that affect most of a wafer.",
}


def _wafer_result(matrix, result: dict, prefix: str, label: str | None = None) -> None:
    a = np.asarray(matrix)
    valid = int((a > 0).sum())
    fail = int((a == 2).sum())
    _metrics([
        ("Predicted pattern", result["label"], "Pattern classification is not a physical root-cause diagnosis."),
        ("Model confidence", f'{result["confidence"]:.1%}', "Uncalibrated class probability; not a production acceptance guarantee."),
        ("Failed die fraction", f'{fail / valid:.1%}', "Failed dies divided by valid dies in the submitted map."),
        ("Recorded label", label or "Unknown", "Dataset reference label; unavailable for new uploads."),
    ])
    st.write("")
    left, right = st.columns([1, 1.1])
    with left, st.container(border=True):
        st.subheader("Categorical wafer map")
        _plot(_wafer_figure(a), f"{prefix}_map", 350)
        st.caption(f"{a.shape[0]} × {a.shape[1]} cells · {valid:,} valid dies · {fail:,} failed dies")
    with right, st.container(border=True):
        st.subheader("Class probabilities")
        _plot(_probability_figure(result["probabilities"]), f"{prefix}_probabilities", 350)
        st.caption("Uncalibrated model outputs; displayed for comparison between classes.")
    if "gradcam" in result:
        left, right = st.columns([1, 1.1])
        with left, st.container(border=True):
            st.subheader("CNN / Grad-CAM")
            _plot(_wafer_figure(resize_map(a), result["gradcam"]), f"{prefix}_gradcam", 330)
        with right:
            st.subheader("Where the CNN is responding")
            st.write(f'The heatmap shows relative positive activation for **{result["label"]}**, the predicted class. Warmer regions contributed more strongly to this model response.')
            st.caption("Computed from the trained CNN's final convolutional activations and class gradient. A highlighted area is not a verified defect location or physical cause.")
    with st.expander("Investigation checklist", expanded=True):
        st.write(INVESTIGATIONS[result["label"]])
        st.caption("These are engineering follow-up hypotheses, not causes established by the public dataset. Confirm them using linked tool, recipe, lot, metrology and inspection evidence.")


def _wafer_page(reports: dict, artifact_dir: Path, root: Path) -> None:
    _heading("Wafer inspection", "Read the spatial pattern. Compare the model response. Investigate the evidence.")
    model_label = st.radio("Inference model", ["Random Forest", "CNN + Grad-CAM"], horizontal=True, key="wafer_model")
    kind = "cnn" if model_label == "CNN + Grad-CAM" else "spatial"
    samples_tab, upload_tab = st.tabs(["Held-out examples", "Upload a wafer map"])
    with samples_tab:
        samples = reports["wafer"]["samples"]
        a, b = st.columns([1, 2])
        selected_class = a.selectbox("Reference pattern", ["All"] + CLASSES, key="wafer_class")
        filtered = [s for s in samples if selected_class == "All" or s["label"] == selected_class]
        ids = [s["id"] for s in filtered]
        if st.session_state.get("wafer_record") not in ids:
            st.session_state["wafer_record"] = ids[0]
        selected = b.selectbox("Wafer record", ids, key="wafer_record")
        sample = next(s for s in filtered if s["id"] == selected)
        st.caption(f'{sample["lot"]} · held-out test observation · inference runs with the selected trained model')
        result = predict_wafer_map(sample["map"], artifact_dir, kind)
        _wafer_result(sample["map"], result, "wafer_sample", sample["label"])
        _download_json("Download this map", {"map": sample["map"]}, f'{sample["id"]}.json', "wafer_sample_download")
    with upload_tab:
        st.write("Upload one rectangular **JSON or CSV** matrix. Use **0 = outside**, **1 = pass**, **2 = fail**. Each side must contain 5–256 cells; the model uses a 40 × 40 nearest-neighbor input.")
        st.caption("Files are processed by this Streamlit server in your session. The app does not save uploaded files to disk or send them to an external prediction service. Maximum 4 MiB.")
        with st.form("wafer_upload_form"):
            upload = st.file_uploader("Wafer map file", type=["json", "csv"], max_upload_size=4, key="wafer_upload")
            submit = st.form_submit_button("Predict wafer map", type="primary")
        if submit:
            st.session_state.pop("wafer_upload_result", None)
            if upload is None:
                st.error("Choose a wafer JSON or CSV file first.")
            else:
                try:
                    matrix = parse_wafer_upload(upload.getvalue(), upload.name)
                    result = predict_wafer_map(matrix, artifact_dir, kind)
                    st.session_state["wafer_upload_result"] = {"map": matrix.tolist(), "result": result, "kind": kind}
                except (ValueError, TypeError, KeyError) as exc:
                    st.error(str(exc))
        saved = st.session_state.get("wafer_upload_result")
        if saved and saved["kind"] == kind:
            st.success("Wafer prediction complete.")
            _wafer_result(saved["map"], saved["result"], "wafer_upload")
            _download_json("Download wafer prediction", saved["result"], "wafer_prediction.json", "wafer_result_download")
        elif saved:
            st.info("The inference model changed. Select Predict wafer map to calculate a new result.")
        st.download_button("Download example wafer CSV", (root / "examples/wafer_map.csv").read_bytes(),
                           "wafer_map.csv", "text/csv", key="wafer_example_csv", on_click="ignore")


def _validation_threshold(report: dict) -> None:
    with st.expander("Validation threshold explorer", expanded=True):
        st.caption("Explore the trade-off on validation records. Saved test results and the trained model's inference threshold stay fixed.")
        threshold = st.slider("Investigation threshold", 0.0, 1.0, float(report["threshold"]),
                              .005, key="alert_threshold", format="%.3f")
        data = report["validation_predictions"]
        y = np.array([x["y_true"] for x in data])
        predicted = np.array([x["score"] >= threshold for x in data])
        tp, fp = int(((y == 1) & predicted).sum()), int(((y == 0) & predicted).sum())
        fn = int(((y == 1) & ~predicted).sum())
        _metrics([("Validation alerts", str(tp + fp), "Records with model score at or above the selected threshold."),
                  ("Validation recall", f'{tp / max(tp + fn, 1):.1%}', "Detected failures / all validation failures."),
                  ("Validation precision", f'{tp / max(tp + fp, 1):.1%}', "True failures / validation alerts."),
                  ("Validation false alerts", str(fp), "Passing validation records that trigger an alert.")])
        fig = go.Figure()
        for name, color in [("precision", BLUE), ("recall", TEAL), ("f1", CORAL)]:
            fig.add_trace(go.Scatter(x=[r["threshold"] for r in report["threshold_curve"]],
                                    y=[r[name] for r in report["threshold_curve"]], name=name.title(),
                                    mode="lines", line=dict(color=color)))
        fig.add_vline(x=threshold, line_color="#e8bf76", line_dash="dot")
        fig.update_xaxes(title="Threshold", range=[0, 1])
        fig.update_yaxes(title="Validation metric", range=[0, 1.03], tickformat=".0%")
        _plot(fig, "sensor_threshold_curve", 280)


def _sensor_page(reports: dict, artifact_dir: Path, root: Path) -> None:
    report = reports["sensor"]
    _heading("Sensor intelligence", "From 590 process signals to a ranked list of model associations.")
    examples, upload_tab = st.tabs(["Inspect a process record", "Upload sensor records"])
    with examples:
        samples = report["samples"]
        selected = st.selectbox("Process record", [x["id"] for x in samples], key="sensor_record")
        sample = next(x for x in samples if x["id"] == selected)
        score = sample["score"]
        _metrics([("Failure score", f"{score:.1%}", "Uncalibrated model score, not a measured failure probability."),
                  ("Model decision", "Flag" if score >= report["threshold"] else "Pass", "Uses the fixed validation-selected F2 threshold."),
                  ("Recorded outcome", "Fail" if sample["y_true"] else "Pass", "Ground truth from the dataset."),
                  ("Missing sensors", str(sum(v is None for v in sample["values"])), "Missing values use training-only median imputation.")])
        st.caption(f'{sample["id"]} · {sample["timestamp"][:10]} · test split · selected model {report["best_model"]} · fixed threshold {report["threshold"]:.4f}')
        method = st.radio("Explanation method", ["SHAP", "Sensor sensitivity"], key="explanation_method", horizontal=True)
        shap_sample = next((s for s in report.get("shap", {}).get("samples", []) if s["id"] == selected), None)
        left, right = st.columns([1.25, 1])
        with left, st.container(border=True):
            if method == "SHAP" and shap_sample:
                st.subheader("What moved this prediction?")
                _plot(_contribution_figure(shap_sample["contributions"], unit="SHAP contribution · log-odds"), "sensor_explanation", 370)
                st.caption("Saved TreeExplainer output for this held-out observation. Coral increases the failure log-odds; teal decreases it. Shown contributions are the 12 largest by magnitude.")
                st.caption(f'Base log-odds: {shap_sample["base_value"]:.3f}; sum of omitted contributions: {shap_sample["omitted_contribution_sum"]:.3f}.')
            else:
                if method == "SHAP":
                    st.info("Saved SHAP values are available for 12 reference records. This record is shown with sensor sensitivity, labeled below.")
                st.subheader("Sensor sensitivity")
                _plot(_contribution_figure(sample["explanation"], unit="Score − score after median replacement"), "sensor_explanation", 370)
                st.caption("One sensor at a time is replaced with its training median. This local score change is a sensitivity measure, not SHAP, an additive decomposition, or causal evidence.")
        with right, st.container(border=True):
            st.subheader("Raw sensor readings")
            query = st.text_input("Find a sensor", placeholder="e.g. sensor_103", key="sensor_search")
            rows = [{"Sensor": f"sensor_{i:03d}", "Reading": value, "Missing": value is None}
                    for i, value in enumerate(sample["values"]) if query.lower().strip() in f"sensor_{i:03d}"]
            st.dataframe(pd.DataFrame(rows, columns=["Sensor", "Reading", "Missing"]), hide_index=True, height=360)
            st.caption("Sensor IDs are anonymous. Physical names such as temperature or pressure cannot be assigned without a process dictionary.")
        _download_json("Download this sensor record", {"rows": [sample["values"]]}, f"{selected}.json", "sensor_sample_download")
    with upload_tab:
        st.write("Upload **1–100 records**, each with **590 sensor values**, ordered `sensor_000` through `sensor_589`. JSON accepts a row, a list of rows, or `{'rows': [...]}` with standard JSON double quotes. Use `null` for missing values.")
        st.caption("CSV accepts a header with all 590 sensor IDs in order, or numeric rows without a header. Blank / null / NaN CSV cells are treated as missing. Files are processed in your Streamlit session; maximum 4 MiB.")
        with st.form("sensor_upload_form"):
            uploaded = st.file_uploader("Sensor readings file", type=["json", "csv"], max_upload_size=4, key="sensor_upload")
            submit = st.form_submit_button("Predict sensor records", type="primary")
        if submit:
            st.session_state.pop("sensor_upload_result", None)
            if uploaded is None:
                st.error("Choose a sensor JSON or CSV file first.")
            else:
                try:
                    rows = parse_sensor_upload(uploaded.getvalue(), uploaded.name)
                    st.session_state["sensor_upload_result"] = predict_sensor_rows(rows, artifact_dir)
                except (ValueError, TypeError, KeyError) as exc:
                    st.error(str(exc))
        result = st.session_state.get("sensor_upload_result")
        if result:
            st.success(f'{len(result["predictions"])} sensor prediction(s) complete.')
            table = [{"Record": i + 1, "Failure score": r["score"], "Decision": "Flag" if r["prediction"] else "Pass"}
                     for i, r in enumerate(result["predictions"])]
            st.dataframe(pd.DataFrame(table), hide_index=True, column_config={"Failure score": st.column_config.NumberColumn(format="%.5f")})
            which = st.selectbox("Explain uploaded record", list(range(1, len(table) + 1)), key="sensor_uploaded_index")
            _plot(_contribution_figure(result["predictions"][which - 1]["explanation"], unit="Score change under median replacement"), "sensor_uploaded_explanation", 330)
            st.caption(f'Live sensor sensitivity · fixed validation-selected threshold {result["threshold"]:.4f}. This is not a causal root-cause ranking.')
            _download_json("Download sensor predictions", result, "sensor_predictions.json", "sensor_result_download")
        st.download_button("Download example sensor CSV", (root / "examples/sensor_record.csv").read_bytes(),
                           "sensor_record.csv", "text/csv", key="sensor_example_csv", on_click="ignore")
    _validation_threshold(report)


def _feature_page(reports: dict) -> None:
    _heading("Feature space", "See what remains when hundreds of signals become a smaller representation.")
    dataset = st.radio("Dataset", ["SECOM sensors", "WM-811K spatial"], horizontal=True, key="feature_dataset")
    if dataset == "SECOM sensors":
        report, pca = reports["sensor"], reports["sensor"]["pca"]
        components = st.slider("Components to inspect", 1, pca["n_components"], min(40, pca["n_components"]), key="pca_components")
        retained = pca["cumulative_variance"][components - 1]
        _metrics([("Raw dimensions", "590", None), ("Usable dimensions", str(pca["input_dimensions"]), "Training-only quality filtering."),
                  ("Selected components", str(components), "This explorer changes the variance marker; models are not retrained."),
                  ("Variance retained", f"{retained:.1%}", "Cumulative variance fitted using the training partition only.")])
        left, right = st.columns([1, 1.1])
        with left, st.container(border=True):
            st.subheader("Cumulative explained variance")
            fig = go.Figure(go.Scatter(x=list(range(1, pca["n_components"] + 1)), y=pca["cumulative_variance"],
                mode="lines", fill="tozeroy", line=dict(color=TEAL), fillcolor="rgba(97,225,203,.08)"))
            fig.add_hline(y=.95, line_dash="dot", line_color=CORAL)
            fig.add_vline(x=components, line_dash="dot", line_color="#e8bf76")
            fig.update_xaxes(title="Number of components")
            fig.update_yaxes(title="Explained variance", tickformat=".0%", range=[0, 1])
            _plot(fig, "pca_variance", 345)
            st.caption(f'{pca["n_components"]} components reach the 95% variance target. PCA retains variance, not necessarily failure discrimination.')
        with right, st.container(border=True):
            st.subheader("First two principal components")
            split = st.selectbox("Show partition", ["All", "train", "validation", "test"], key="feature_split")
            points = [p for p in pca["scatter"] if split == "All" or p["split"] == split]
            fig = go.Figure()
            for label, name, color in [(0, "Pass", TEAL), (1, "Fail", CORAL)]:
                subset = [p for p in points if p["label"] == label]
                fig.add_trace(go.Scattergl(x=[p["x"] for p in subset], y=[p["y"] for p in subset],
                    text=[f'Row {p["row_index"]} · {p["split"]}' for p in subset], mode="markers", name=name,
                    marker=dict(size=6, color=color, opacity=.7), hovertemplate="%{text}<br>PC1 %{x:.2f} · PC2 %{y:.2f}<extra>%{fullData.name}</extra>"))
            fig.update_xaxes(title="PC1")
            fig.update_yaxes(title="PC2")
            _plot(fig, "pca_scatter", 295)
            st.caption(f'{len(points):,} records displayed · first two components explain {pca["cumulative_variance"][1]:.1%}. The component slider does not change this fixed 2D projection.')
        st.subheader("Reduction choices, measured on validation")
        df = pd.DataFrame([{"Model": m["algorithm"], "Reduction": m["reduction"], "Dimensions": m["dimensions"],
                             "Validation AP": m["validation_ap"], "Test AP": m["test"]["average_precision"]} for m in report["models"]])
        st.dataframe(df, hide_index=True)
        st.caption("All imputers, scalers, feature selectors and PCA transforms are fit inside training pipelines. The selected XGBoost model uses all 450 usable dimensions.")
    else:
        w = reports["wafer"]
        _metrics([("Spatial descriptors", "37", "Radial, sector, density, shape and neighborhood measurements."),
                  ("PCA dimensions at 95%", str(next(m for m in w["models"] if m["id"] == "lr-pca")["dimensions"]), None),
                  ("Plotted holdout maps", str(len(w["embedding"])), "First 450 test records, not a balanced or complete plot of all wafers.")])
        left, right = st.columns([1.2, 1])
        with left, st.container(border=True):
            st.subheader("Spatial PCA projection")
            fig = go.Figure()
            for name, color in zip(CLASSES, PALETTE):
                subset = [p for p in w["embedding"] if p["label"] == name]
                fig.add_trace(go.Scatter(x=[p["x"] for p in subset], y=[p["y"] for p in subset], mode="markers", name=name,
                                         marker=dict(size=7, opacity=.7, color=color)))
            fig.update_xaxes(title="PC1")
            fig.update_yaxes(title="PC2")
            _plot(fig, "wafer_pca", 400)
            st.caption("Standardization and PCA are fit on training wafers. Only saved test embeddings are displayed.")
        with right, st.container(border=True):
            st.subheader("Random Forest feature importance")
            _plot(_contribution_figure(w["importance"][:12], "value", "Impurity-based importance"), "wafer_importance", 400)
            st.caption("Global impurity importance can favor correlated or frequently split features. It does not identify a physical manufacturing cause.")


def _confusion_figure(matrix, names: list[str], normalize: bool) -> go.Figure:
    counts = np.asarray(matrix)
    fractions = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    z = fractions if normalize else counts
    labels = [[f"{v:.0%}" if normalize else f"{int(v):,}" for v in row] for row in z]
    fig = go.Figure(go.Heatmap(z=z, x=names, y=names, text=labels, texttemplate="%{text}",
        colorscale=[[0, "#152332"], [1, TEAL]], showscale=True,
        customdata=counts, hovertemplate="Actual %{y}<br>Predicted %{x}<br>Count %{customdata:,}<extra></extra>"))
    fig.update_xaxes(title="Predicted class", side="bottom")
    fig.update_yaxes(title="Actual class", autorange="reversed")
    return fig


def _evaluation_page(reports: dict) -> None:
    _heading("Model evaluation", "Fixed holdout results. Validation selects the model; unseen data measures it.")
    dataset = st.radio("Evaluation task", ["SECOM sensors", "WM-811K spatial", "CNN"], horizontal=True, key="eval_dataset")
    task = {"SECOM sensors": "sensor", "WM-811K spatial": "wafer", "CNN": "cnn"}[dataset]
    report = reports[task]
    if task == "cnn":
        chosen = report
        st.caption(f'Compact CNN · selected epoch {report["best_epoch"]} · {report["split"]["train"]:,} training maps from a pool of {report["split"]["training_pool"]:,} · full validation and test partitions retained')
    else:
        ids = [m["id"] for m in report["models"]]
        if st.session_state.get("eval_model") not in ids:
            st.session_state["eval_model"] = report["best_model"]
        selected = st.selectbox("Evaluated model", ids, key="eval_model")
        chosen = next(m for m in report["models"] if m["id"] == selected)
        st.caption(f'Selected for inference: {report["best_model"]} · {report["split"]["test"]:,} test records · model comparisons do not change the inference model')
    test = chosen["test"]
    if task == "sensor":
        _metrics([("Test average precision", f'{test["average_precision"]:.3f}', None),
                  ("Test recall", f'{test["recall"]:.1%}', None), ("Test precision", f'{test["precision"]:.1%}', None),
                  ("Test ROC AUC", f'{test["roc_auc"]:.3f}', None)])
        names = ["Pass", "Fail"]
        st.info(f'Selected threshold for this evaluated model: {chosen["threshold"]:.4f}. SECOM has only 21 failures in the test split, so these estimates have substantial uncertainty.')
    else:
        _metrics([("Test accuracy", f'{test["accuracy"]:.1%}', None),
                  ("Test macro F1", f'{test["macro_f1"]:.3f}', "Equal weight for all nine classes."),
                  ("Test balanced accuracy", f'{test["balanced_accuracy"]:.1%}', "Mean per-class recall."),
                  ("Shared lots across splits", str(report["split"]["group_overlap"]), None)])
        names = CLASSES
    left, right = st.columns([1.15, 1])
    with left, st.container(border=True):
        st.subheader("Holdout confusion matrix")
        normalized = st.checkbox("Normalize by actual class", value=True, key="normalize_confusion")
        _plot(_confusion_figure(chosen["confusion"], names, normalized), "evaluation_confusion", 450 if task != "sensor" else 320)
    with right, st.container(border=True):
        if task == "sensor":
            st.subheader("Compare all sensor pipelines")
            data = [{"Model": m["id"], "Dimensions": m["dimensions"], "Validation AP": m["validation_ap"],
                     "Test AP": m["test"]["average_precision"], "Test recall": m["test"]["recall"]} for m in report["models"]]
            st.dataframe(pd.DataFrame(data), hide_index=True, height=375)
        else:
            st.subheader("Per-class performance")
            # Derive from the selected model's confusion matrix, not another model's cached report.
            cm = np.asarray(chosen["confusion"], dtype=float)
            precision = np.diag(cm) / np.maximum(cm.sum(axis=0), 1)
            recall = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)
            f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-15)
            table = pd.DataFrame({"Class": names, "Precision": precision, "Recall": recall, "F1": f1,
                                  "Support": cm.sum(axis=1).astype(int)})
            st.dataframe(table, hide_index=True, height=365)
            scratch = names.index("Scratch")
            st.caption(f'Scratch recall for this model: {int(cm[scratch, scratch])}/{int(cm[scratch].sum())} = {recall[scratch]:.1%}. Inspect minority classes before choosing a deployment threshold or model.')
    if task == "cnn":
        st.subheader("CNN training history")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[r["epoch"] for r in report["history"]], y=[r["validation_macro_f1"] for r in report["history"]],
                                mode="lines+markers", name="Validation macro F1", line=dict(color=TEAL)))
        fig.add_vline(x=report["best_epoch"], line_dash="dot", line_color=CORAL)
        fig.update_xaxes(title="Epoch", dtick=1)
        fig.update_yaxes(title="Macro F1", range=[0, 1])
        _plot(fig, "cnn_history", 300)
    elif task == "wafer":
        st.subheader("Spatial model comparison")
        st.dataframe(pd.DataFrame([{"Model": m["id"], "Dimensions": m["dimensions"], "Validation macro F1": m["validation_f1"],
                                    "Test macro F1": m["test"]["macro_f1"], "Test accuracy": m["test"]["accuracy"]}
                                   for m in report["models"]]), hide_index=True)
    _download_json("Download evaluation report", report, f"{task}_evaluation.json", "evaluation_download")


def _data_page(reports: dict, root: Path, artifact_dir: Path) -> None:
    _heading("Data & pipeline", "A reproducible path from public manufacturing data to measured model behavior.")
    s, w, c = reports["sensor"], reports["wafer"], reports["cnn"]
    left, right = st.columns(2)
    with left, st.container(border=True):
        st.subheader("SECOM / process sensors")
        st.write("1,567 records · 590 anonymous sensor columns · 104 failed observations")
        st.markdown("[UCI source and attribution](https://archive.ics.uci.edu/dataset/179/secom) · CC BY 4.0")
        st.write("**Preparation:** training-only missingness filtering, median imputation, removal of constant features, and scaling where required.")
        st.write("**Comparison:** Logistic Regression, Random Forest and XGBoost, each with no reduction, SelectKBest or PCA.")
        st.write("**Selection:** validation average precision chooses the model. Validation F2 chooses the fixed alert threshold.")
    with right, st.container(border=True):
        st.subheader("WM-811K / wafer maps")
        st.write("811,457 source maps · 172,950 labeled · 169,657 modeled after cleaning")
        st.markdown("[Original dataset listing](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map)")
        st.write("**Preparation:** exclude unlabeled records, 2 malformed maps, 3,263 duplicates and 28 conflicting-label rows. Preserve the nine original classes.")
        st.write("**Spatial models:** 37 features, Random Forest and Logistic Regression, with a PCA alternative.")
        st.write("**CNN:** two-channel 40 × 40 maps, three convolutional blocks, 18,000 training examples, full validation and test sets.")
    st.subheader("Partition audit")
    st.dataframe(pd.DataFrame([
        {"Task": "Sensors", "Train": s["split"]["train"], "Validation": s["split"]["validation"], "Test": s["split"]["test"], "Strategy": "Stratified random; seed 42"},
        {"Task": "Wafer spatial", "Train": w["split"]["train"], "Validation": w["split"]["validation"], "Test": w["split"]["test"], "Strategy": "Lot-disjoint; seed 42"},
        {"Task": "Wafer CNN", "Train": c["split"]["train"], "Validation": c["split"]["validation"], "Test": c["split"]["test"], "Strategy": "Subset of spatial train; same validation/test"},
    ]), hide_index=True)
    st.subheader("Dimensionality pipeline")
    st.info("590 raw sensors → training-only quality filtering and imputation → 450 usable sensors → three compared feature representations")
    for col, title, detail in zip(st.columns(3), ["All usable features", "SelectKBest", "Principal components"],
                                  ["450 dimensions", "40 selected sensors", "154 components · 95% variance"]):
        with col, st.container(border=True):
            st.subheader(title)
            st.write(detail)
    st.caption("These are the three compared SECOM representations. Preprocessing is learned from training records; validation/test rows are transformed without fitting.")
    with st.expander("Research limits and root-cause validation", expanded=True):
        st.markdown("""
- **Separate evidence streams:** these datasets cannot be joined by wafer, lot or process event.
- **Anonymous sensors:** predictive feature IDs cannot be assigned physical process meanings from SECOM alone.
- **Associations, not established causes:** SHAP, sensitivity and Grad-CAM explain model behavior. Verify process causes with linked manufacturing evidence and controlled follow-up.
- **Class imbalance:** read macro F1 and minority-class recall alongside accuracy; the Random Forest detects only 6 of 246 Scratch test examples.
- **Generalization:** SECOM uses a random stratified split rather than a future production window. Wafer splits keep lots separate. Neither is a validated production acceptance system.
        """)
    st.subheader("Runtime readiness")
    status = model_status(artifact_dir)
    st.dataframe(pd.DataFrame([{"Model": name, "Artifact present": ready} for name, ready in status.items()]), hide_index=True)
    st.caption("This native app uses packaged trained models and reports. It starts without an API key, a separate FastAPI service, or a full training-data download.")
    for name in ["STREAMLIT_DEPLOY.md", "docs/METHODOLOGY.md"]:
        path = root / name
        if path.exists():
            st.download_button(f"Download {path.stem.replace('_', ' ').lower()}", path.read_bytes(), path.name,
                               "text/markdown", key=f"doc_{path.stem}", on_click="ignore")


def main(root: Path | None = None) -> None:
    root = Path(root or Path(__file__).resolve().parents[1]).resolve()
    artifact_dir = root / "artifacts"
    st.set_page_config(page_title="WaferIQ · Manufacturing intelligence", page_icon="◉", layout="wide",
                       initial_sidebar_state="expanded")
    _style()
    with st.sidebar:
        st.markdown('<div class="brand">Wafer<span>IQ</span></div><div class="brand-sub">Manufacturing intelligence</div>', unsafe_allow_html=True)
        page = st.radio("Workspace", PAGES, key="page", label_visibility="collapsed")
        st.divider()
        st.markdown('<div class="eyebrow">PROJECT WORKSPACE</div>', unsafe_allow_html=True)
        st.caption("SECOM + WM-811K\n\nReal data · trained artifacts\n\nSeed 42 · fixed holdout results")
        st.divider()
        st.caption("Explore evidence.\nValidate causes with process context.")
    try:
        reports = load_reports(artifact_dir)
        missing = [name for name, ready in model_status(artifact_dir).items() if not ready]
        if missing:
            raise FileNotFoundError("Missing trained model artifacts: " + ", ".join(missing))
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        st.error(f"The deployment is missing a required asset: {exc}")
        st.info("Deploy the complete Streamlit package, including artifacts/, examples/, waferiq/ and .streamlit/. See STREAMLIT_DEPLOY.md.")
        st.stop()
    routes = {
        "Overview": lambda: _overview(reports),
        "Wafer inspection": lambda: _wafer_page(reports, artifact_dir, root),
        "Sensor intelligence": lambda: _sensor_page(reports, artifact_dir, root),
        "Feature space": lambda: _feature_page(reports),
        "Model evaluation": lambda: _evaluation_page(reports),
        "Data & pipeline": lambda: _data_page(reports, root, artifact_dir),
    }
    routes[page]()
    st.divider()
    st.caption("WAFERIQ · Semiconductor quality research · Public-data evaluation · Native Streamlit workspace")
