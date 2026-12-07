
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = APP_DIR.parent

MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

ALLOWED_IMAGE_TYPES = ["jpg", "jpeg", "png"]

CLASSIFICATION_CLASS_NAMES = ["Bird", "Drone"]

CLASSIFICATION_MODELS = {
    "Custom CNN": {
        "path": str(MODELS_DIR / "classification" / "best_custom_cnn_compatible.keras"),
        "input_size": (224, 224),
        "preprocess_mode": "raw",
        "description": "Lightweight convolutional neural network trained from scratch.",
    },
    "ResNet50": {
        "path": str(MODELS_DIR / "classification" / "best_resnet50_compatible.keras"),
        "input_size": (224, 224),
        "preprocess_mode": "raw",
        "description": "Transfer learning model using ResNet50 backbone.",
    },
    "MobileNetV2": {
        "path": str(MODELS_DIR / "classification" / "best_mobilenetv2_compatible.keras"),
        "input_size": (224, 224),
        "preprocess_mode": "raw",
        "description": "Lightweight transfer learning model using MobileNetV2 backbone.",
    },
    "EfficientNetB0": {
        "path": str(MODELS_DIR / "classification" / "best_efficientnetb0_compatible.keras"),
        "input_size": (224, 224),
        "preprocess_mode": "raw",
        "description": "Compound-scaled transfer learning model using EfficientNetB0.",
    },
}

YOLO_DEFAULT_MODEL_PATH = str(MODELS_DIR / "detection" / "best.pt")

DEFAULT_CONFIDENCE_THRESHOLD = 0.25
