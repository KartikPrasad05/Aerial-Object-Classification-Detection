"""
AeroWatch — Results & Evaluation Page.

Displays real exported training/evaluation artifacts (plots and CSV logs)
from `results/` or uploaded Colab exports, without fabricating any metrics.
"""

import csv
import html
from pathlib import Path

import streamlit as st
from PIL import Image

from utils import config
from utils.ui import (
    inject_aerowatch_theme,
    render_page_header,
    status_pill_html,
)

st.set_page_config(
    page_title="Results | AeroWatch",
    page_icon=":material/analytics:",
    layout="wide",
)

inject_aerowatch_theme()

render_page_header(
    title="Model Results & Evaluation",
    subtitle="Inspect exported training curves, confusion matrices, and evaluation logs from your Colab runs.",
    badge="Evaluation Artifacts",
)

# ---------------------------------------------------------------------------
# Resolve paths safely (resilient to Streamlit hot-reload)
# ---------------------------------------------------------------------------
results_path = Path(getattr(config, "RESULTS_DIR", config.PROJECT_ROOT / "results"))
classification_models = config.CLASSIFICATION_MODELS
yolo_model_path = config.YOLO_DEFAULT_MODEL_PATH

image_extensions = {".png", ".jpg", ".jpeg"}
plot_files: list[Path] = []
csv_files: list[Path] = []

if results_path.is_dir():
    for item in sorted(results_path.rglob("*")):
        if item.is_file():
            suffix = item.suffix.lower()
            if suffix in image_extensions:
                plot_files.append(item)
            elif suffix == ".csv":
                csv_files.append(item)

classification_ready = sum(
    Path(cfg["path"]).is_file() for cfg in classification_models.values()
)
yolo_ready = Path(yolo_model_path).is_file()

# ---------------------------------------------------------------------------
# Summary KPI Cards
# ---------------------------------------------------------------------------
c1, c2, c3, c4 = st.columns(4)

with c1:
    st.markdown(
        f'<div class="aw-kpi-card">'
        f'<div class="aw-kpi-label">Classification Weights</div>'
        f'<div class="aw-kpi-value">{classification_ready} / {len(classification_models)}</div>'
        f'<div class="aw-kpi-meta">Trained Keras models verified</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

with c2:
    st.markdown(
        f'<div class="aw-kpi-card">'
        f'<div class="aw-kpi-label">YOLOv8 Weights</div>'
        f'<div class="aw-kpi-value">{"Ready" if yolo_ready else "Pending"}</div>'
        f'<div class="aw-kpi-meta">Detection checkpoint status</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

with c3:
    st.markdown(
        f'<div class="aw-kpi-card">'
        f'<div class="aw-kpi-label">Evaluation Plots</div>'
        f'<div class="aw-kpi-value">{len(plot_files)}</div>'
        f'<div class="aw-kpi-meta">Artifacts found in results/</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

with c4:
    st.markdown(
        f'<div class="aw-kpi-card">'
        f'<div class="aw-kpi-label">Metric Logs (CSV)</div>'
        f'<div class="aw-kpi-value">{len(csv_files)}</div>'
        f'<div class="aw-kpi-meta">CSV logs found in results/</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

st.markdown('<div style="height:0.6rem;"></div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Tabbed Evaluation Workspace
# ---------------------------------------------------------------------------
tab_overview, tab_plots, tab_logs = st.tabs(
    ["Model Readiness & Specs", "Evaluation Plots", "Metric Logs (CSV)"]
)

with tab_overview:
    col_cls, col_det = st.columns(2, gap="large")

    with col_cls:
        st.markdown(
            '<div class="aw-card">'
            '<div class="aw-card-title">'
            '<span>Classification Architectures</span>'
            '<span class="aw-header-badge">Bird vs. Drone</span>'
            '</div>'
            '<p class="aw-card-body">'
            'Configured TensorFlow/Keras backbones and their expected input pipelines. '
            'Evaluation metrics (Accuracy, Precision, Recall, F1) appear once exported from Colab.'
            '</p>'
            '</div>',
            unsafe_allow_html=True,
        )

        spec_rows = []
        for name, cfg in classification_models.items():
            ready = Path(cfg["path"]).is_file()
            spec_rows.append(
                {
                    "Model": name,
                    "Input Size": f"{cfg['input_size'][0]}x{cfg['input_size'][1]}",
                    "Preprocessing": cfg["preprocess_mode"],
                    "Weights Status": "Ready" if ready else "Not Found",
                }
            )
        st.dataframe(spec_rows, use_container_width=True, hide_index=True)

    with col_det:
        st.markdown(
            '<div class="aw-card">'
            '<div class="aw-card-title">'
            '<span>Object Detection Architecture</span>'
            '<span class="aw-header-badge">Ultralytics YOLOv8</span>'
            '</div>'
            '<p class="aw-card-body">'
            'Independent YOLOv8 bounding-box pipeline. Exported <code>results.png</code>, '
            '<code>confusion_matrix.png</code>, and <code>results.csv</code> can be placed '
            'in <code>results/</code> or previewed in the tabs.'
            '</p>'
            '</div>',
            unsafe_allow_html=True,
        )

        yolo_pill = status_pill_html(yolo_ready, "Ready", "Not Found")
        st.markdown(
            f'<div class="aw-registry-row">'
            f'<div>'
            f'<div class="aw-registry-name">YOLOv8 Checkpoint</div>'
            f'<div class="aw-registry-path">{html.escape(yolo_model_path)}</div>'
            f'</div>'
            f'{yolo_pill}'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            f'<div class="aw-notice aw-notice-cyan" style="margin-top:0.65rem;">'
            f'<strong>Artifacts Folder:</strong> <code>{html.escape(str(results_path))}</code><br>'
            f'Drop your Colab evaluation plots and CSV logs into this folder to have them '
            f'automatically indexed here.'
            f'</div>',
            unsafe_allow_html=True,
        )

with tab_plots:
    if plot_files:
        cols = st.columns(2, gap="large")
        for idx, plot_file in enumerate(plot_files):
            with cols[idx % 2]:
                rel_name = plot_file.relative_to(results_path)
                st.markdown(
                    f'<div class="aw-card">'
                    f'<div class="aw-card-title" style="margin-bottom:0.4rem;">'
                    f'{html.escape(str(rel_name))}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                st.image(str(plot_file), use_container_width=True)
    else:
        st.markdown(
            f'<div class="aw-notice">'
            f'<strong>No plot files found in <code>{html.escape(str(results_path))}</code>.</strong><br>'
            f'You can place exported PNG/JPG plots in that folder, or upload one below to inspect it.'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="aw-section-label">Quick Plot Inspector</div>', unsafe_allow_html=True)
    uploaded_plot = st.file_uploader(
        "Preview an exported evaluation plot (PNG, JPG)",
        type=["png", "jpg", "jpeg"],
        key="results_plot_uploader",
    )
    if uploaded_plot is not None:
        st.image(Image.open(uploaded_plot), caption=uploaded_plot.name, use_container_width=True)

with tab_logs:
    if csv_files:
        for csv_file in csv_files:
            rel_name = csv_file.relative_to(results_path)
            with st.expander(f"{rel_name}", expanded=True):
                try:
                    with open(csv_file, mode="r", encoding="utf-8", newline="") as handle:
                        rows = list(csv.DictReader(handle))
                    if rows:
                        st.dataframe(rows, use_container_width=True, hide_index=True)
                    else:
                        st.caption("CSV file is empty.")
                except Exception as exc:
                    st.error(f"Could not read {rel_name}: {exc}")
    else:
        st.markdown(
            f'<div class="aw-notice">'
            f'<strong>No CSV logs found in <code>{html.escape(str(results_path))}</code>.</strong><br>'
            f'Place your Colab <code>results.csv</code> or metrics export in that folder, '
            f'or upload a CSV file below to inspect its contents.'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="aw-section-label">Quick CSV Inspector</div>', unsafe_allow_html=True)
    uploaded_csv = st.file_uploader(
        "Preview an exported metrics CSV",
        type=["csv"],
        key="results_csv_uploader",
    )
    if uploaded_csv is not None:
        try:
            decoded = uploaded_csv.getvalue().decode("utf-8").splitlines()
            rows = list(csv.DictReader(decoded))
            if rows:
                st.dataframe(rows, use_container_width=True, hide_index=True)
            else:
                st.caption("Uploaded CSV file is empty.")
        except Exception as exc:
            st.error(f"Could not parse CSV: {exc}")
