import numpy as np
from PIL import Image
from pathlib import Path
from iot_anomaly.config import RANDOM_SEED, THERMAL_DIR, ensure_dirs
import logging

logger = logging.getLogger(__name__)

def generate_thermal_image(size=32, anomaly_type=None, seed=None):
    rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()
    img = np.zeros((size, size), dtype=np.float32)
    cx, cy = size // 2, size // 2
    for i in range(size):
        for j in range(size):
            d = np.sqrt((i - cx) ** 2 + (j - cy) ** 2)
            val = 0.5 + 0.3 * np.exp(-d / (size / 3))
            val += rng.normal(0, 0.02)
            img[i, j] = np.clip(val, 0, 1)

    if anomaly_type == "hotspot":
        hx = rng.integers(2, size - 2)
        hy = rng.integers(2, size - 2)
        for i in range(max(0, hx - 2), min(size, hx + 3)):
            for j in range(max(0, hy - 2), min(size, hy + 3)):
                d = np.sqrt((i - hx) ** 2 + (j - hy) ** 2)
                img[i, j] = np.clip(img[i, j] + 0.4 * np.exp(-d), 0, 1)
    elif anomaly_type == "asymmetry":
        for i in range(size):
            for j in range(size):
                if j > size // 2:
                    img[i, j] = np.clip(img[i, j] + 0.15, 0, 1)
    elif anomaly_type == "overheat":
        for i in range(size):
            for j in range(size):
                d = np.sqrt((i - 0) ** 2 + (j - 0) ** 2)
                if d < size / 2:
                    img[i, j] = np.clip(img[i, j] + 0.25 * np.exp(-d / (size / 4)), 0, 1)

    return (img * 255).astype(np.uint8)

def generate_thermal_dataset(seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)
    ensure_dirs()

    counts = {
        "train_normal": 400,
        "validation_normal": 100,
        "test_normal": 100,
        "test_anomaly": 100,
    }

    for subset, count in counts.items():
        anomaly_type = None
        sub_seed = seed + hash(subset) % 10000
        sub_rng = np.random.default_rng(sub_seed)
        dest = THERMAL_DIR / subset
        dest.mkdir(parents=True, exist_ok=True)
        for i in range(count):
            if subset == "test_anomaly":
                at = sub_rng.choice(["hotspot", "asymmetry", "overheat"])
                img = generate_thermal_image(anomaly_type=at, seed=sub_seed + i)
            else:
                img = generate_thermal_image(anomaly_type=None, seed=sub_seed + i)
            Image.fromarray(img, mode="L").save(dest / f"{i:04d}.png")

        logger.info(f"Generated {count} images in {subset}")

def load_thermal_images(subset):
    import numpy as np
    from PIL import Image
    path = THERMAL_DIR / subset
    images = []
    for f in sorted(path.glob("*.png")):
        img = Image.open(f).convert("L")
        arr = np.array(img, dtype=np.float32) / 255.0
        images.append(arr)
    return np.array(images).reshape(-1, 32, 32, 1)

def get_thermal_partitions():
    X_train = load_thermal_images("train_normal")
    X_val = load_thermal_images("validation_normal")
    X_test_normal = load_thermal_images("test_normal")
    X_test_anomaly = load_thermal_images("test_anomaly")
    X_test = np.concatenate([X_test_normal, X_test_anomaly], axis=0)
    y_test = np.array([0] * len(X_test_normal) + [1] * len(X_test_anomaly))
    return X_train, X_val, X_test, y_test
