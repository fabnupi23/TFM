"""Synthetic thermal images (32x32, grayscale) and image preprocessing."""

from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, UnidentifiedImageError

from iot_anomaly.exceptions import InvalidImageError

logger = logging.getLogger(__name__)

IMAGE_SIZE = 32
AnomalyType = Literal["hotspot", "asymmetry", "overheat"]
ANOMALY_TYPES: tuple[AnomalyType, ...] = ("hotspot", "asymmetry", "overheat")

DEFAULT_COUNTS: dict[str, int] = {
    "train_normal": 400,
    "validation_normal": 100,
    "test_normal": 100,
    "test_anomaly": 100,
}
# Fixed per-subset seed offsets. The original implementation used ``hash(subset)``,
# which is randomised per Python process (PYTHONHASHSEED) and made the dataset
# non-reproducible between runs.
_SUBSET_SEED_OFFSET: dict[str, int] = {
    "train_normal": 1_000,
    "validation_normal": 2_000,
    "test_normal": 3_000,
    "test_anomaly": 4_000,
}


def generate_thermal_image(
    size: int = IMAGE_SIZE, anomaly_type: AnomalyType | None = None, seed: int | None = None
) -> np.ndarray:
    """Return a ``(size, size)`` uint8 image of a radially heated component."""
    rng = np.random.default_rng(seed)
    rows, cols = np.mgrid[0:size, 0:size]
    centre = size // 2
    dist_centre = np.hypot(rows - centre, cols - centre)
    img = 0.5 + 0.3 * np.exp(-dist_centre / (size / 3)) + rng.normal(0, 0.02, (size, size))
    img = np.clip(img, 0, 1)

    if anomaly_type == "hotspot":
        hx, hy = rng.integers(2, size - 2, size=2)
        dist_hot = np.hypot(rows - hx, cols - hy)
        patch = (np.abs(rows - hx) <= 2) & (np.abs(cols - hy) <= 2)
        img = np.where(patch, np.clip(img + 0.4 * np.exp(-dist_hot), 0, 1), img)
    elif anomaly_type == "asymmetry":
        img = np.where(cols > size // 2, np.clip(img + 0.15, 0, 1), img)
    elif anomaly_type == "overheat":
        dist_corner = np.hypot(rows, cols)
        boost = 0.25 * np.exp(-dist_corner / (size / 4))
        img = np.where(dist_corner < size / 2, np.clip(img + boost, 0, 1), img)
    elif anomaly_type is not None:
        raise ValueError(f"Unknown anomaly type: {anomaly_type!r}")

    return (img * 255).astype(np.uint8)


def generate_thermal_dataset(
    output_dir: Path, seed: int = 42, counts: dict[str, int] | None = None
) -> None:
    """Write PNG images into ``output_dir/<subset>/NNNN.png`` (deterministic)."""
    counts = counts or DEFAULT_COUNTS
    for subset, count in counts.items():
        sub_seed = seed + _SUBSET_SEED_OFFSET[subset]
        type_rng = np.random.default_rng(sub_seed)
        dest = output_dir / subset
        dest.mkdir(parents=True, exist_ok=True)
        for stale in dest.glob("*.png"):
            stale.unlink()
        for i in range(count):
            anomaly: AnomalyType | None = None
            if subset == "test_anomaly":
                anomaly = ANOMALY_TYPES[int(type_rng.integers(len(ANOMALY_TYPES)))]
            img = generate_thermal_image(anomaly_type=anomaly, seed=sub_seed + i)
            Image.fromarray(img).save(dest / f"{i:04d}.png")
        logger.info("Generated %d images in %s", count, dest)


def load_thermal_images(directory: Path) -> np.ndarray:
    """Load every PNG of ``directory`` as a float array of shape ``(n, 32, 32, 1)``."""
    files = sorted(directory.glob("*.png"))
    if not files:
        raise FileNotFoundError(f"No PNG images found in {directory}")
    images = [np.asarray(Image.open(f).convert("L"), dtype=np.float32) / 255.0 for f in files]
    return np.stack(images).reshape(-1, IMAGE_SIZE, IMAGE_SIZE, 1)


def get_thermal_partitions(
    thermal_dir: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``X_train, X_val, X_test, y_test`` (train/val contain only normal images)."""
    X_train = load_thermal_images(thermal_dir / "train_normal")
    X_val = load_thermal_images(thermal_dir / "validation_normal")
    X_test_normal = load_thermal_images(thermal_dir / "test_normal")
    X_test_anomaly = load_thermal_images(thermal_dir / "test_anomaly")
    X_test = np.concatenate([X_test_normal, X_test_anomaly], axis=0)
    y_test = np.array([0] * len(X_test_normal) + [1] * len(X_test_anomaly), dtype=np.int64)
    return X_train, X_val, X_test, y_test


def image_bytes_to_array(image_bytes: bytes) -> np.ndarray:
    """Decode an uploaded image into a ``(1, 32, 32, 1)`` float array in ``[0, 1]``.

    Raises:
        InvalidImageError: if the bytes are not a decodable image.
    """
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            gray = img.convert("L").resize((IMAGE_SIZE, IMAGE_SIZE))
            arr = np.asarray(gray, dtype=np.float32) / 255.0
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError("File is not a valid image") from exc
    return arr.reshape(1, IMAGE_SIZE, IMAGE_SIZE, 1)


def array_to_png_base64(arr: np.ndarray) -> str:
    """Encode a float image in ``[0, 1]`` as a base64 PNG string."""
    import base64

    pixels = np.clip(np.squeeze(arr) * 255, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(pixels).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")
