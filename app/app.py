"""
AeroWatch — Home Dashboard for Aerial Object Classification & Detection.
"""

import html
from pathlib import Path

import streamlit as st

from utils.config import (
    CLASSIFICATION_CLASS_NAMES,
    CLASSIFICATION_MODELS,
    YOLO_DEFAULT_MODEL_PATH,
)
from utils.ui import (
    inject_aerowatch_theme,
    render_page_header,
)

st.set_page_config(
    page_title="AeroWatch | Aerial Object Classification & Detection",
    page_icon=":material/radar:",
    layout="wide",
)

inject_aerowatch_theme()

render_page_header(
    title="AeroWatch — Aerial Object Classification & Detection",
    subtitle=(
        "Aerospace computer-vision suite combining TensorFlow/Keras image "
        "classification with Ultralytics YOLOv8 object detection."
    ),
    badge="Dual-Pipeline Suite",
)

# ---------------------------------------------------------------------------
# Compute real model-weight availability from configured paths
# ---------------------------------------------------------------------------
classification_statuses = {
    name: Path(cfg["path"]).is_file() for name, cfg in CLASSIFICATION_MODELS.items()
}
yolo_available = Path(YOLO_DEFAULT_MODEL_PATH).is_file()

total_models = len(CLASSIFICATION_MODELS) + 1
available_models = sum(classification_statuses.values()) + int(yolo_available)

# ---------------------------------------------------------------------------
# Compact Overview Cards
# ---------------------------------------------------------------------------
k1, k2, k3, k4 = st.columns(4)

with k1:
    st.markdown(
        f'<div class="aw-kpi-card">'
        f'<div class="aw-kpi-label">Classification Models</div>'
        f'<div class="aw-kpi-value">{len(CLASSIFICATION_MODELS)}</div>'
        f'<div class="aw-kpi-meta">Custom CNN, ResNet50, MobileNet, EfficientNetB0</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

with k2:
    st.markdown(
        '<div class="aw-kpi-card">'
        '<div class="aw-kpi-label">Detection Model</div>'
        '<div class="aw-kpi-value">YOLOv8</div>'
        '<div class="aw-kpi-meta">Ultralytics PyTorch (.pt) bounding-box pipeline</div>'
        '</div>',
        unsafe_allow_html=True,
    )

with k3:
    classes_str = " / ".join(CLASSIFICATION_CLASS_NAMES)
    st.markdown(
        f'<div class="aw-kpi-card">'
        f'<div class="aw-kpi-label">Dataset Classes</div>'
        f'<div class="aw-kpi-value">{len(CLASSIFICATION_CLASS_NAMES)}</div>'
        f'<div class="aw-kpi-meta">{html.escape(classes_str)}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

with k4:
    st.markdown(
        f'<div class="aw-kpi-card">'
        f'<div class="aw-kpi-label">Model Availability</div>'
        f'<div class="aw-kpi-value">{available_models} / {total_models}</div>'
        f'<div class="aw-kpi-meta">Weights verified at configured paths</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Visual Pipeline Previews & Explanations
# ---------------------------------------------------------------------------
st.markdown('<div class="aw-section-label">Vision Pipelines</div>', unsafe_allow_html=True)

CLASSIFICATION_PREVIEW_SVG = (
    '<svg viewBox="0 0 420 170" width="100%" xmlns="http://www.w3.org/2000/svg" '
    'style="border-radius:6px; border:1px solid #1E293B; background:#091020; display:block;">'
    '<defs>'
    '<linearGradient id="sky1" x1="0" y1="0" x2="0" y2="1">'
    '<stop offset="0%" stop-color="#0F1C36"/><stop offset="100%" stop-color="#091020"/>'
    '</linearGradient>'
    '</defs>'
    '<rect width="420" height="170" fill="url(#sky1)"/>'
    '<line x1="0" y1="42" x2="420" y2="42" stroke="#1E293B" stroke-width="0.7" stroke-dasharray="4 4"/>'
    '<line x1="0" y1="85" x2="420" y2="85" stroke="#1E293B" stroke-width="0.7" stroke-dasharray="4 4"/>'
    '<line x1="0" y1="128" x2="420" y2="128" stroke="#1E293B" stroke-width="0.7" stroke-dasharray="4 4"/>'
    '<line x1="140" y1="0" x2="140" y2="170" stroke="#1E293B" stroke-width="0.7" stroke-dasharray="4 4"/>'
    '<line x1="280" y1="0" x2="280" y2="170" stroke="#1E293B" stroke-width="0.7" stroke-dasharray="4 4"/>'
    # Bird silhouette (left)
    '<path d="M95 86 Q112 68 128 80 Q144 68 161 86 Q142 82 128 90 Q114 82 95 86 Z" fill="#38BDF8" opacity="0.85"/>'
    '<rect x="78" y="106" width="100" height="22" rx="4" fill="#111A2E" stroke="#38BDF8" stroke-opacity="0.5"/>'
    '<text x="128" y="121" fill="#E2E8F0" font-family="monospace" font-size="10" text-anchor="middle">CLASS: BIRD</text>'
    # Divider
    '<line x1="210" y1="22" x2="210" y2="148" stroke="#334155" stroke-width="1"/>'
    # Drone silhouette (right)
    '<line x1="274" y1="74" x2="318" y2="92" stroke="#22D3EE" stroke-width="2.2"/>'
    '<line x1="318" y1="74" x2="274" y2="92" stroke="#22D3EE" stroke-width="2.2"/>'
    '<rect x="287" y="77" width="18" height="12" rx="3" fill="#22D3EE"/>'
    '<circle cx="272" cy="73" r="8" fill="none" stroke="#67E8F9" stroke-width="1.4" stroke-dasharray="3 2"/>'
    '<circle cx="320" cy="73" r="8" fill="none" stroke="#67E8F9" stroke-width="1.4" stroke-dasharray="3 2"/>'
    '<circle cx="272" cy="93" r="8" fill="none" stroke="#67E8F9" stroke-width="1.4" stroke-dasharray="3 2"/>'
    '<circle cx="320" cy="93" r="8" fill="none" stroke="#67E8F9" stroke-width="1.4" stroke-dasharray="3 2"/>'
    '<rect x="246" y="106" width="100" height="22" rx="4" fill="#111A2E" stroke="#22D3EE" stroke-opacity="0.6"/>'
    '<text x="296" y="121" fill="#22D3EE" font-family="monospace" font-size="10" text-anchor="middle">CLASS: DRONE</text>'
    '<text x="12" y="18" fill="#64748B" font-family="monospace" font-size="9">ILLUSTRATIVE PREVIEW · WHOLE-FRAME LABEL</text>'
    '</svg>'
)

DETECTION_PREVIEW_SVG = (
    '<svg viewBox="0 0 420 170" width="100%" xmlns="http://www.w3.org/2000/svg" '
    'style="border-radius:6px; border:1px solid #1E293B; background:#091020; display:block;">'
    '<defs>'
    '<linearGradient id="sky2" x1="0" y1="0" x2="0" y2="1">'
    '<stop offset="0%" stop-color="#0F1C36"/><stop offset="100%" stop-color="#091020"/>'
    '</linearGradient>'
    '</defs>'
    '<rect width="420" height="170" fill="url(#sky2)"/>'
    '<line x1="0" y1="42" x2="420" y2="42" stroke="#1E293B" stroke-width="0.7" stroke-dasharray="4 4"/>'
    '<line x1="0" y1="85" x2="420" y2="85" stroke="#1E293B" stroke-width="0.7" stroke-dasharray="4 4"/>'
    '<line x1="0" y1="128" x2="420" y2="128" stroke="#1E293B" stroke-width="0.7" stroke-dasharray="4 4"/>'
    # Drone + Bounding Box
    '<rect x="70" y="48" width="108" height="72" rx="2" fill="rgba(34,211,238,0.06)" stroke="#22D3EE" stroke-width="1.6"/>'
    '<rect x="70" y="32" width="74" height="16" rx="2" fill="#22D3EE"/>'
    '<text x="75" y="43" fill="#08101E" font-family="monospace" font-size="9" font-weight="bold">DRONE · BBOX</text>'
    '<line x1="104" y1="74" x2="144" y2="94" stroke="#E2E8F0" stroke-width="2"/>'
    '<line x1="144" y1="74" x2="104" y2="94" stroke="#E2E8F0" stroke-width="2"/>'
    '<rect x="116" y="79" width="16" height="10" rx="2" fill="#22D3EE"/>'
    # Bird + Bounding Box
    '<rect x="256" y="64" width="94" height="62" rx="2" fill="rgba(52,211,153,0.06)" stroke="#34D399" stroke-width="1.6"/>'
    '<rect x="256" y="48" width="68" height="16" rx="2" fill="#34D399"/>'
    '<text x="261" y="59" fill="#08101E" font-family="monospace" font-size="9" font-weight="bold">BIRD · BBOX</text>'
    '<path d="M276 96 Q290 80 303 91 Q316 80 330 96 Q315 92 303 99 Q291 92 276 96 Z" fill="#E2E8F0" opacity="0.9"/>'
    '<text x="12" y="18" fill="#64748B" font-family="monospace" font-size="9">ILLUSTRATIVE PREVIEW · SPATIAL BOUNDING BOXES</text>'
    '</svg>'
)

p1, p2 = st.columns(2, gap="large")

with p1:
    st.markdown(
        f'<div class="aw-card">'
        f'<div class="aw-card-title">'
        f'<span>Image Classification</span>'
        f'<span class="aw-header-badge">TensorFlow / Keras</span>'
        f'</div>'
        f'{CLASSIFICATION_PREVIEW_SVG}'
        f'<p class="aw-card-body" style="margin-top:0.75rem;">'
        f'Assigns a single class label (<strong>Bird</strong> or <strong>Drone</strong>) '
        f'and confidence score to an entire aerial image.'
        f'</p>'
        f'<ul class="aw-card-list">'
        f'<li>Supports Custom CNN, ResNet50, MobileNet, and EfficientNetB0</li>'
        f'<li>Applies backbone-specific preprocessing before inference</li>'
        f'<li>Open <strong>Image Classification</strong> in the sidebar to run inference</li>'
        f'</ul>'
        f'</div>',
        unsafe_allow_html=True,
    )

with p2:
    st.markdown(
        f'<div class="aw-card">'
        f'<div class="aw-card-title">'
        f'<span>Object Detection</span>'
        f'<span class="aw-header-badge">Ultralytics YOLOv8</span>'
        f'</div>'
        f'{DETECTION_PREVIEW_SVG}'
        f'<p class="aw-card-body" style="margin-top:0.75rem;">'
        f'Localizes one or more objects inside an aerial frame with spatial '
        f'bounding boxes, class labels, and confidence scores.'
        f'</p>'
        f'<ul class="aw-card-list">'
        f'<li>Loads trained YOLOv8 weights (<code>.pt</code>) independently</li>'
        f'<li>Adjustable confidence threshold and structured coordinate table</li>'
        f'<li>Open <strong>Object Detection</strong> in the sidebar to run detection</li>'
        f'</ul>'
        f'</div>',
        unsafe_allow_html=True,
    )
