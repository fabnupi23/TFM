"""Shared fixtures.

Every test writes to a temporary directory: the real ``data/`` and ``artifacts/``
folders are never touched.
"""

from __future__ import annotations

import io
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from iot_anomaly.config import Settings
from iot_anomaly.data.thermal import AnomalyType, generate_thermal_image

API_KEY = "test-api-key"

# Small but representative sizes so the full pipeline trains in seconds.
SMALL_SENSOR_SAMPLES = 1500
SMALL_THERMAL_COUNTS = {
    "train_normal": 80,
    "validation_normal": 40,
    "test_normal": 20,
    "test_anomaly": 20,
}
SMALL_EPOCHS = 8


def make_settings(root: Path, **overrides: object) -> Settings:
    return Settings(
        data_dir=root / "data",
        artifacts_dir=root / "artifacts",
        api_key=API_KEY,  # type: ignore[arg-type]
        _env_file=None,  # type: ignore[call-arg]
        **overrides,  # type: ignore[arg-type]
    )


def png_bytes(anomaly_type: AnomalyType | None = None, seed: int = 123) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(generate_thermal_image(anomaly_type=anomaly_type, seed=seed)).save(
        buf, format="PNG"
    )
    return buf.getvalue()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    s = make_settings(tmp_path)
    s.ensure_dirs()
    return s


@dataclass(frozen=True)
class TrainingRun:
    settings: Settings
    results: dict[str, Any]


@pytest.fixture(scope="session")
def training_run(tmp_path_factory: pytest.TempPathFactory) -> TrainingRun:
    """Run the real training pipeline once (small data) and share its artifacts."""
    from iot_anomaly.training.pipeline import run_pipeline

    s = make_settings(tmp_path_factory.mktemp("trained"))
    results = run_pipeline(
        s,
        epochs=SMALL_EPOCHS,
        n_sensor_samples=SMALL_SENSOR_SAMPLES,
        thermal_counts=SMALL_THERMAL_COUNTS,
        make_figures=True,
    )
    return TrainingRun(settings=s, results=results)


@pytest.fixture(scope="session")
def trained_settings(training_run: TrainingRun) -> Settings:
    return training_run.settings


@pytest.fixture
def client(trained_settings: Settings, tmp_path: Path) -> Iterator[TestClient]:
    """API client backed by trained models and a fresh, per-test database."""
    from iot_anomaly.api.main import create_app

    s = trained_settings.model_copy(update={"db_path": tmp_path / "predictions.db"})
    with TestClient(create_app(s)) as test_client:
        yield test_client


@pytest.fixture
def untrained_client(settings: Settings) -> Iterator[TestClient]:
    """API client with no model artifacts available."""
    from iot_anomaly.api.main import create_app

    with TestClient(create_app(settings)) as test_client:
        yield test_client


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)
