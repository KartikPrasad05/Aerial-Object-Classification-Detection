"""
Ultralytics YOLOv8 object detection utilities.

This module is intentionally kept separate from TensorFlow classification logic.
It handles loading trained YOLOv8 weights (.pt) and running bounding-box object
detection on aerial images.
"""

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import streamlit as st
from PIL import Image


def is_yolo_model_available(model_path: str) -> bool:
    """Return True if a trained YOLOv8 weights file exists at `model_path`."""
    return bool(model_path) and Path(model_path).is_file()


@st.cache_resource(show_spinner="Loading YOLOv8 model...")
def load_yolo_model(model_path: str) -> Any:
    """
    Load and cache a trained Ultralytics YOLOv8 model from `.pt` weights.

    Raises:
        FileNotFoundError: If `model_path` does not exist on disk.
    """
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"YOLOv8 weights file not found at: '{model_path}'. "
            "Train your YOLOv8 model first and update YOLO_DEFAULT_MODEL_PATH "
            "in app/utils/config.py or provide the path in the sidebar."
        )

    from ultralytics import YOLO

    return YOLO(str(path))


def run_object_detection(
    model: Any,
    image: Image.Image,
    conf_threshold: float = 0.25,
) -> tuple[Image.Image, list[dict[str, Any]]]:
    """
    Perform YOLOv8 object detection on a PIL image.

    Args:
        model: Loaded `ultralytics.YOLO` instance.
        image: Input PIL image.
        conf_threshold: Minimum confidence score for returned detections.

    Returns:
        A tuple of `(annotated_image, detections)` where:
        - `annotated_image` is a PIL Image with bounding boxes and labels drawn.
        - `detections` is a list of dicts with `class_name`, `confidence`, and `bbox`.
    """
    rgb_array = np.asarray(image.convert("RGB"))
    results = model.predict(source=rgb_array, conf=conf_threshold, verbose=False)
    result = results[0]

    # Ultralytics `.plot()` returns an annotated BGR image array
    annotated_bgr = result.plot()
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    annotated_image = Image.fromarray(annotated_rgb)

    detections: list[dict[str, Any]] = []
    if result.boxes is not None and len(result.boxes) > 0:
        names = result.names or {}
        for box in result.boxes:
            cls_id = int(box.cls[0].item())
            confidence = float(box.conf[0].item())
            x1, y1, x2, y2 = [int(round(coord)) for coord in box.xyxy[0].tolist()]

            detections.append(
                {
                    "class_name": names.get(cls_id, f"Class {cls_id}"),
                    "confidence": confidence,
                    "bbox": [x1, y1, x2, y2],
                }
            )

    return annotated_image, detections
