from pathlib import Path
import cv2
import numpy as np

from config import IMG_SIZE


def load_image_rgb(path: str | Path) -> np.ndarray:
    """Read an image from disk and convert it from BGR to RGB."""
    img_bgr = cv2.imread(str(path))
    if img_bgr is None:
        raise ValueError(f"Could not read image at '{path}'.")
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def preprocess_image(path: str | Path, scale_01: bool = False) -> np.ndarray:
    """Load and resize an image into (224, 224, 3) RGB format for MobileNetV2."""
    img_rgb = load_image_rgb(path)
    img_resized = cv2.resize(img_rgb, IMG_SIZE).astype(np.float32)
    if scale_01:
        img_resized /= 255.0
    return img_resized


def prepare_model_input(
    path: str | Path, has_rescaling: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Return (original_rgb_uint8, model_ready_batch) for inference."""
    img_rgb = load_image_rgb(path)
    img_resized = cv2.resize(img_rgb, IMG_SIZE).astype(np.float32)
    if not has_rescaling:
        img_resized /= 255.0
    img_batch = np.expand_dims(img_resized, axis=0)
    return img_rgb, img_batch
