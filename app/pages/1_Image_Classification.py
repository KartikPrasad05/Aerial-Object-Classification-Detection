"""
AeroWatch — Image Classification Page (TensorFlow / Keras).
"""

import html

import streamlit as st
from PIL import Image

from utils.classification import (
    is_model_available,
    load_classification_model,
    predict_image,
)
from utils.config import (
    ALLOWED_IMAGE_TYPES,
    CLASSIFICATION_CLASS_NAMES,
    CLASSIFICATION_MODELS,
)
from utils.ui import (
    inject_aerowatch_theme,
    render_page_header,
    status_pill_html,
)

st.set_page_config(
    page_title="Image Classification | AeroWatch",
    page_icon=":material/category:",
    layout="wide",
)

inject_aerowatch_theme()

render_page_header(
    title="Image Classification",
    subtitle="Classify an aerial image as Bird or Drone using a trained TensorFlow/Keras model.",
    badge="TensorFlow / Keras",
)

# ---------------------------------------------------------------------------
# Sidebar: Model Selection & Configurable Weights Path
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="aw-section-label">Model Configuration</div>', unsafe_allow_html=True)

    selected_model_name = st.selectbox(
        "Classification Architecture",
        options=list(CLASSIFICATION_MODELS.keys()),
    )

    model_cfg = CLASSIFICATION_MODELS[selected_model_name]
    st.caption(model_cfg["description"])

    model_path = st.text_input(
        "Weights Path (.h5 / .keras)",
        value=model_cfg["path"],
        help="Configured in app/utils/config.py. Override here if needed.",
    )

    weights_ready = is_model_available(model_path)
    st.markdown(
        f"""
        <div style="display:flex; justify-content:space-between; align-items:center;
                    padding:0.45rem 0.65rem; background:#0F172A; border:1px solid #1E293B;
                    border-radius:6px; margin-top:0.35rem;">
            <span style="font-size:0.78rem; color:#94A3B8;">Status</span>
            {status_pill_html(weights_ready)}
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption(
        f"Input size: `{model_cfg['input_size'][0]}x{model_cfg['input_size'][1]}` · "
        f"Preprocessing: `{model_cfg['preprocess_mode']}`"
    )

# ---------------------------------------------------------------------------
# Main Area: Upload & Side-by-Side Preview / Results
# ---------------------------------------------------------------------------
uploaded_file = st.file_uploader(
    "Upload Aerial Image (JPG, JPEG, PNG)",
    type=ALLOWED_IMAGE_TYPES,
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    width, height = image.size

    col_img, col_res = st.columns([1, 1], gap="large")

    with col_img:
        st.markdown('<div class="aw-section-label">Input Preview</div>', unsafe_allow_html=True)
        st.image(image, use_container_width=True)
        st.caption(f"File: `{uploaded_file.name}` · Resolution: `{width} × {height} px`")

    with col_res:
        st.markdown('<div class="aw-section-label">Classification Output</div>', unsafe_allow_html=True)

        if not weights_ready:
            st.markdown(
                f"""
                <div class="aw-notice aw-notice-warn">
                    <strong>Model weights unavailable.</strong><br>
                    No file was found at <code>{html.escape(model_path)}</code>.<br><br>
                    Train the <strong>{html.escape(selected_model_name)}</strong> model,
                    save the <code>.h5</code> or <code>.keras</code> weights, and place
                    them at the configured path (or update the path in the sidebar).
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            run_clicked = st.button(
                "Run Classification",
                type="primary",
                use_container_width=True,
            )

            if run_clicked:
                try:
                    model = load_classification_model(model_path)
                    result = predict_image(
                        model=model,
                        image=image,
                        target_size=model_cfg["input_size"],
                        preprocess_mode=model_cfg["preprocess_mode"],
                        class_names=CLASSIFICATION_CLASS_NAMES,
                    )

                    pred_class = html.escape(str(result["predicted_class"]))
                    confidence_pct = result["confidence"] * 100.0

                    st.markdown(
                        f"""
                        <div class="aw-result-card">
                            <div class="aw-kpi-label">Model: {html.escape(selected_model_name)}</div>
                            <div class="aw-result-grid">
                                <div>
                                    <div class="aw-result-label">Predicted Class</div>
                                    <div class="aw-result-value aw-result-accent">{pred_class}</div>
                                </div>
                                <div>
                                    <div class="aw-result-label">Confidence</div>
                                    <div class="aw-result-value">{confidence_pct:.2f}%</div>
                                </div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    st.progress(min(max(result["confidence"], 0.0), 1.0))

                    st.markdown(
                        '<div class="aw-section-label">Class Probability Distribution</div>',
                        unsafe_allow_html=True,
                    )
                    prob_rows = [
                        {"Class": label, "Probability": f"{prob * 100:.2f}%"}
                        for label, prob in result["probabilities"].items()
                    ]
                    st.dataframe(prob_rows, use_container_width=True, hide_index=True)

                except Exception as exc:
                    st.error(f"Classification failed: {exc}")
            else:
                st.markdown(
                    """
                    <div class="aw-notice aw-notice-cyan">
                        Model weights are ready. Click <strong>Run Classification</strong>
                        to evaluate the uploaded image.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
else:
    st.markdown(
        """
        <div class="aw-notice">
            Upload a <code>.jpg</code>, <code>.jpeg</code>, or <code>.png</code> aerial image
            above to preview it and run classification.
        </div>
        """,
        unsafe_allow_html=True,
    )
