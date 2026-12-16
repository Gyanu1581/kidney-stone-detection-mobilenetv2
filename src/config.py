from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_RAW_DIR = PROJECT_ROOT / "dataset_raw"
MODEL_DIR = PROJECT_ROOT / "model"
MODEL_PATH = MODEL_DIR / "kidney_stone_model.h5"
HEATMAP_OUTPUT_PATH = PROJECT_ROOT / "heatmap_result.jpg"

KAGGLE_DATASET = "orvile/axial-ct-imaging-dataset-kidney-stone-detection"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 123

_ORIGINAL_DIR_NAMES = ("Original_Dataset", "Original Dataset")


def find_dataset_dir(base_raw: Path = DATASET_RAW_DIR) -> Path:
    """Locate the clean class-labeled dataset directory inside dataset_raw."""
    if not base_raw.exists():
        raise FileNotFoundError(
            f"Dataset directory not found at '{base_raw}'. "
            "Run 'python src/download_dataset.py' or 'python src/reset_data.py' first."
        )

    for name in _ORIGINAL_DIR_NAMES:
        candidate = base_raw / name
        if candidate.is_dir():
            return candidate

    for path in sorted(base_raw.rglob("*")):
        if path.is_dir() and path.name in _ORIGINAL_DIR_NAMES:
            return path

    # Fallback: support datasets extracted directly into dataset_raw/<class_name>
    class_dirs = [
        p for p in base_raw.iterdir() if p.is_dir() and not p.name.startswith(".")
    ]
    if class_dirs:
        return base_raw

    raise FileNotFoundError(
        f"Could not find class directories inside '{base_raw}'. "
        "Run 'python src/reset_data.py' to download a clean copy."
    )
