
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st
from PIL import Image

from utils.config import CLASSIFICATION_CLASS_NAMES


def is_model_available(model_path: str) -> bool:
    return bool(model_path) and Path(model_path).is_file()


@st.cache_resource(show_spinner="Loading classification model...")
def load_classification_model(model_path: str) -> Any:
    path = Path(model_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Classification model not found: {model_path}"
        )

    import tensorflow as tf

    filename = path.name.lower()
    custom_objects = {}

    # ResNet50 has its own internal preprocessing Lambda.
    if "resnet50" in filename:
        custom_objects = {
            "preprocess_input":
                tf.keras.applications.resnet50.preprocess_input,
        }

    # MobileNetV2 has its own internal preprocessing Lambda.
    elif "mobilenetv2" in filename:
        mobilenet_preprocess = (
            tf.keras.applications.mobilenet_v2.preprocess_input
        )

        custom_objects = {
            "preprocess_input": mobilenet_preprocess,
            "mobilenet_v2.preprocess_input": mobilenet_preprocess,
            "mobilenet_v2>preprocess_input": mobilenet_preprocess,
        }

    model = tf.keras.models.load_model(
        str(path),
        custom_objects=custom_objects,
        compile=False,
        safe_mode=False,
    )

    return model


def preprocess_image(
    image: Image.Image,
    target_size: tuple[int, int] = (224, 224),
    preprocess_mode: str = "raw",
) -> np.ndarray:

    rgb_image = image.convert("RGB").resize(target_size)

    img_array = np.asarray(rgb_image, dtype=np.float32)
    batch = np.expand_dims(img_array, axis=0)

    if preprocess_mode == "raw":
        return batch

    if preprocess_mode == "mobilenetv2":
        import tensorflow as tf
        return tf.keras.applications.mobilenet_v2.preprocess_input(batch)

    if preprocess_mode == "resnet50":
        import tensorflow as tf
        return tf.keras.applications.resnet50.preprocess_input(batch)

    if preprocess_mode == "efficientnet":
        import tensorflow as tf
        return tf.keras.applications.efficientnet.preprocess_input(batch)

    return batch / 255.0


def predict_image(
    model: Any,
    image: Image.Image,
    target_size: tuple[int, int] = (224, 224),
    preprocess_mode: str = "raw",
    class_names: list[str] | None = None,
) -> dict[str, Any]:

    labels = class_names or CLASSIFICATION_CLASS_NAMES

    batch = preprocess_image(
        image=image,
        target_size=target_size,
        preprocess_mode=preprocess_mode,
    )

    raw_preds = np.asarray(model.predict(batch, verbose=0))
    preds = raw_preds[0]

    if preds.ndim == 0 or preds.shape[0] == 1:
        prob_class_1 = float(np.clip(preds.item(), 0.0, 1.0))
        prob_class_0 = 1.0 - prob_class_1
        probs = [prob_class_0, prob_class_1]

    else:
        probs = [float(p) for p in preds]
        total = sum(probs)

        if total > 0 and not np.isclose(total, 1.0, atol=1e-2):
            exp_scores = np.exp(preds - np.max(preds))
            probs = [
                float(p)
                for p in (exp_scores / np.sum(exp_scores))
            ]

    predicted_idx = int(np.argmax(probs))

    predicted_label = (
        labels[predicted_idx]
        if predicted_idx < len(labels)
        else f"Class {predicted_idx}"
    )

    probability_map = {
        labels[i] if i < len(labels) else f"Class {i}": probs[i]
        for i in range(len(probs))
    }

    return {
        "predicted_class": predicted_label,
        "confidence": float(probs[predicted_idx]),
        "probabilities": probability_map,
    }
