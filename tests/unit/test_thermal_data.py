import os
import subprocess
import sys

import numpy as np
import pytest

from iot_anomaly.data.thermal import (
    IMAGE_SIZE,
    array_to_png_base64,
    generate_thermal_dataset,
    generate_thermal_image,
    get_thermal_partitions,
    image_bytes_to_array,
    load_thermal_images,
)
from iot_anomaly.exceptions import InvalidImageError
from tests.conftest import png_bytes

COUNTS = {"train_normal": 3, "validation_normal": 2, "test_normal": 2, "test_anomaly": 4}


def test_image_shape_dtype_and_determinism():
    img = generate_thermal_image(seed=5)
    assert img.shape == (IMAGE_SIZE, IMAGE_SIZE)
    assert img.dtype == np.uint8
    np.testing.assert_array_equal(img, generate_thermal_image(seed=5))


@pytest.mark.parametrize("kind", ["hotspot", "asymmetry", "overheat"])
def test_anomalies_raise_the_temperature(kind):
    normal = generate_thermal_image(seed=1).astype(float)
    anomalous = generate_thermal_image(anomaly_type=kind, seed=1).astype(float)
    assert anomalous.mean() > normal.mean()
    assert np.abs(anomalous - normal).max() > 25


def test_unknown_anomaly_type_is_rejected():
    with pytest.raises(ValueError, match="Unknown anomaly type"):
        generate_thermal_image(anomaly_type="melted")  # type: ignore[arg-type]


def test_dataset_partitions(tmp_path):
    generate_thermal_dataset(tmp_path, seed=0, counts=COUNTS)
    X_train, X_val, X_test, y_test = get_thermal_partitions(tmp_path)
    assert X_train.shape == (3, 32, 32, 1)
    assert X_val.shape == (2, 32, 32, 1)
    assert X_test.shape == (6, 32, 32, 1)
    assert y_test.tolist() == [0, 0, 1, 1, 1, 1]
    assert X_train.min() >= 0.0 and X_train.max() <= 1.0


def test_regenerating_removes_stale_images(tmp_path):
    generate_thermal_dataset(tmp_path, counts={"train_normal": 5})
    generate_thermal_dataset(tmp_path, counts={"train_normal": 2})
    assert len(list((tmp_path / "train_normal").glob("*.png"))) == 2


def test_load_empty_directory_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_thermal_images(tmp_path)


def _dataset_digest(out_dir: str, hash_seed: str) -> str:
    code = (
        "import sys, hashlib, pathlib\n"
        "from iot_anomaly.data.thermal import generate_thermal_dataset\n"
        "root = pathlib.Path(sys.argv[1])\n"
        f"generate_thermal_dataset(root, seed=42, counts={COUNTS!r})\n"
        "h = hashlib.sha256()\n"
        "for f in sorted(root.rglob('*.png')): h.update(f.read_bytes())\n"
        "print(h.hexdigest())\n"
    )
    env = {**os.environ, "PYTHONHASHSEED": hash_seed}
    out = subprocess.run(
        [sys.executable, "-c", code, out_dir], env=env, capture_output=True, text=True, check=True
    )
    return out.stdout.strip()


def test_dataset_is_reproducible_across_processes(tmp_path):
    """Regression: the original seeding used hash(), which changes per process."""
    a = _dataset_digest(str(tmp_path / "a"), "1")
    b = _dataset_digest(str(tmp_path / "b"), "2")
    assert a == b


def test_image_bytes_roundtrip():
    arr = image_bytes_to_array(png_bytes(seed=3))
    assert arr.shape == (1, 32, 32, 1)
    expected = generate_thermal_image(seed=3) / 255.0
    np.testing.assert_allclose(arr[0, :, :, 0], expected, atol=1e-6)
    assert isinstance(array_to_png_base64(arr[0]), str)


def test_image_bytes_resizes_any_image():
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (100, 60), color=(200, 10, 10)).save(buf, format="JPEG")
    assert image_bytes_to_array(buf.getvalue()).shape == (1, 32, 32, 1)


def test_invalid_image_bytes_raise_domain_error():
    with pytest.raises(InvalidImageError):
        image_bytes_to_array(b"definitely not an image")
