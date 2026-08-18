import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import pytest
from src.config import ensure_dirs

@pytest.fixture(scope="session", autouse=True)
def setup():
    ensure_dirs()

@pytest.fixture
def sample_sensor_data():
    rng = np.random.default_rng(42)
    n = 100
    df = pd.DataFrame({
        "temperature": 70 + rng.normal(0, 1, n),
        "vibration": 1.0 + rng.normal(0, 0.2, n),
        "pressure": 100 + rng.normal(0, 0.3, n),
        "current": 5.0 + rng.normal(0, 0.3, n),
        "rpm": 1400 + rng.normal(0, 20, n),
        "label": [0] * 95 + [1] * 5,
    })
    return df

@pytest.fixture
def sample_sensor_input():
    return {"temperature": 72.5, "vibration": 2.1, "pressure": 101.3, "current": 8.5, "rpm": 1450}

@pytest.fixture
def sample_thermal_image():
    from src.thermal_data import generate_thermal_image
    return generate_thermal_image(seed=42)

@pytest.fixture
def sample_thermal_image_bytes():
    from src.thermal_data import generate_thermal_image
    from PIL import Image
    import io
    img = generate_thermal_image(seed=42)
    pil = Image.fromarray(img, mode="L")
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return buf.getvalue()
