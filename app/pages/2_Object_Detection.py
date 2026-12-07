"""
AeroWatch — Object Detection Page (Ultralytics YOLOv8).
"""

import html

import streamlit as st
from PIL import Image

from utils.config import (
    ALLOWED_IMAGE_TYPES,
    DEFAULT_CONFIDENCE_THRESHOLD,
    YOLO_DEFAULT_MODEL_PATH,
)
from utils.detection import (
    is_yolo_model_available,
    load_yolo_model,
    run_object_detection,
)
from utils.ui import (
    inject_aerowatch_theme,
    render_page_header,
    status_pill_html,
)

st.set_page_config(
    page_title="Object Detection | AeroWatch",
    page_icon=":material/center_focus_strong:",
    layout="wide",
)

inject_aerowatch_theme()

render_page_header(
    title="Object Detection",
    subtitle="Detect aerial targets with Ultralytics YOLOv8 bounding boxes and confidence scores.",
    badge="Ultralytics YOLOv8",
)

# ---------------------------------------------------------------------------
# Sidebar: YOLOv8 Weights Path & Confidence Threshold
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="aw-section-label">Detection Configuration</div>', unsafe_allow_html=True)

    yolo_model_path = YOLO_DEFAULT_MODEL_PATH

    conf_threshold = st.slider(
        "Confidence Threshold",
        min_value=0.05,
        max_value=0.95,
        value=DEFAULT_CONFIDENCE_THRESHOLD,
        step=0.05,
    )

    weights_ready = is_yolo_model_available(yolo_model_path)
    st.markdown(
        f'<div style="display:flex; justify-content:space-between; align-items:center; '
        f'padding:0.45rem 0.65rem; background:#0F172A; border:1px solid #1E293B; '
        f'border-radius:6px; margin-top:0.35rem;">'
        f'<span style="font-size:0.78rem; color:#94A3B8;">Status</span>'
        f'{status_pill_html(weights_ready)}</div>',
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Main Area: Upload & Detection Output
# ---------------------------------------------------------------------------
uploaded_file = st.file_uploader(
    "Upload Aerial Image (JPG, JPEG, PNG)",
    type=ALLOWED_IMAGE_TYPES,
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    width, height = image.size

    if not weights_ready:
        col_img, col_msg = st.columns([1.2, 1], gap="large")
        with col_img:
            st.markdown('<div class="aw-section-label">Input Preview</div>', unsafe_allow_html=True)
            st.image(image, use_container_width=True)
            st.caption(f"File: `{uploaded_file.name}` · Resolution: `{width} × {height} px`")

        with col_msg:
            st.markdown('<div class="aw-section-label">Detection Output</div>', unsafe_allow_html=True)
            st.markdown(
                f"""
                <div class="aw-notice aw-notice-warn">
                    <strong>YOLOv8 weights unavailable.</strong><br>
                    No file was found at <code>{html.escape(yolo_model_path)}</code>.<br><br>
                    Train your YOLOv8 model, place the exported <code>best.pt</code>
                    weights at the configured path, or enter a custom path in the sidebar.
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        run_clicked = st.button("Run Object Detection", type="primary")

        if run_clicked:
            try:
                model = load_yolo_model(yolo_model_path)
                annotated_image, detections = run_object_detection(
                    model=model,
                    image=image,
                    conf_threshold=conf_threshold,
                )

                col_det, col_table = st.columns([1.4, 1], gap="large")

                with col_det:
                    st.markdown(
                        '<div class="aw-section-label">Annotated Output</div>',
                        unsafe_allow_html=True,
                    )
                    st.image(annotated_image, use_container_width=True)
                    st.caption(
                        f"File: `{uploaded_file.name}` · Resolution: `{width} × {height} px` · "
                        f"Threshold: `{conf_threshold:.2f}`"
                    )

                    with st.expander("View Original Image"):
                        st.image(image, use_container_width=True)

                with col_table:
                    st.markdown(
                        '<div class="aw-section-label">Detection Summary</div>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        f"""
                        <div class="aw-kpi-card" style="height:auto; margin-bottom:0.85rem;">
                            <div class="aw-kpi-label">Objects Detected</div>
                            <div class="aw-kpi-value">{len(detections)}</div>
                            <div class="aw-kpi-meta">Confidence threshold ≥ {conf_threshold:.2f}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    if detections:
                        formatted_rows = [
                            {
                                "Class": det["class_name"],
                                "Confidence": f"{det['confidence'] * 100:.2f}%",
                                "Bounding Box [x1, y1, x2, y2]": str(det["bbox"]),
                            }
                            for det in detections
                        ]
                        st.dataframe(
                            formatted_rows,
                            use_container_width=True,
                            hide_index=True,
                        )
                    else:
                        st.markdown(
                            """
                            <div class="aw-notice">
                                <strong>No objects detected.</strong><br>
                                Zero detections met the current confidence threshold.
                                Try lowering the threshold in the sidebar and running again.
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

            except Exception as exc:
                st.error(f"Object detection failed: {exc}")
        else:
            col_img, col_info = st.columns([1.2, 1], gap="large")
            with col_img:
                st.markdown('<div class="aw-section-label">Input Preview</div>', unsafe_allow_html=True)
                st.image(image, use_container_width=True)
                st.caption(f"File: `{uploaded_file.name}` · Resolution: `{width} × {height} px`")
            with col_info:
                st.markdown('<div class="aw-section-label">Detection Output</div>', unsafe_allow_html=True)
                st.markdown(
                    """
                    <div class="aw-notice aw-notice-cyan">
                        YOLOv8 weights are ready. Adjust the confidence threshold in the
                        sidebar if needed, then click <strong>Run Object Detection</strong>.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
else:
    st.markdown(
        """
        <div class="aw-notice">
            Upload a <code>.jpg</code>, <code>.jpeg</code>, or <code>.png</code> aerial image
            above to run YOLOv8 object detection.
        </div>
        """,
        unsafe_allow_html=True,
    )
