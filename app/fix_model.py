import json
import zipfile
from pathlib import Path

MODEL_DIR = Path(
    r"D:\My_Project\Aerial Object Classification & Detection\models\classification"
)

MODELS = [
    "best_custom_cnn.keras",
    "best_resnet50.keras",
    "best_mobilenetv2.keras",
    "best_efficientnetb0.keras",
]


def clean_config(obj):
    if isinstance(obj, dict):
        obj.pop("quantization_config", None)

        for value in obj.values():
            clean_config(value)

    elif isinstance(obj, list):
        for item in obj:
            clean_config(item)


def create_compatible_model(filename):
    source_model = MODEL_DIR / filename
    output_model = MODEL_DIR / filename.replace(
        ".keras", "_compatible.keras"
    )

    if not source_model.exists():
        print(f"NOT FOUND: {filename}")
        return

    try:
        with zipfile.ZipFile(source_model, "r") as source:
            with zipfile.ZipFile(
                output_model,
                "w",
                compression=zipfile.ZIP_DEFLATED
            ) as destination:

                for item in source.infolist():
                    data = source.read(item.filename)

                    if item.filename == "config.json":
                        config = json.loads(data)
                        clean_config(config)
                        data = json.dumps(config).encode("utf-8")

                    destination.writestr(item, data)

        size = output_model.stat().st_size / (1024 * 1024)

        print(f"SUCCESS: {output_model.name}")
        print(f"SIZE: {size:.2f} MB")

    except Exception as error:
        print(f"FAILED: {filename}")
        print(error)


if __name__ == "__main__":
    print("Creating compatible model copies...\n")

    for model in MODELS:
        create_compatible_model(model)

    print("\nProcess completed.")