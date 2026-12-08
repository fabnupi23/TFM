"""End-to-end training pipeline (runs once per session, on small data)."""

import json

import numpy as np
import pytest

from iot_anomaly.data.thermal import get_thermal_partitions
from iot_anomaly.models.thermal import ThermalAnomalyDetector
from iot_anomaly.training.pipeline import main

EXPECTED_MODELS = {"isolation_forest", "baseline_zscore", "thermal_autoencoder"}


def test_pipeline_returns_metrics_for_every_model(training_run):
    assert set(training_run.results) == EXPECTED_MODELS
    for metrics in training_run.results.values():
        assert 0.0 <= metrics["f1"] <= 1.0
        assert metrics["roc_auc"] is not None


def test_pipeline_writes_artifacts(trained_settings):
    s = trained_settings
    for path in (
        s.sensor_model_path,
        s.baseline_model_path,
        s.thermal_model_path,
        s.thermal_calibration_path,
        s.raw_dir / "sensor_data.csv",
    ):
        assert path.exists(), path
    for name in EXPECTED_MODELS | {"comparison"}:
        assert json.loads((s.metrics_dir / f"{name}.json").read_text(encoding="utf-8"))
    figures = {p.name for p in s.figures_dir.glob("*.png")}
    assert {"sensor_roc_pr_curves.png", "thermal_reconstruction_examples.png"} <= figures


def test_models_learn_something_even_on_small_data(training_run):
    assert training_run.results["baseline_zscore"]["roc_auc"] > 0.95
    assert training_run.results["isolation_forest"]["roc_auc"] > 0.9
    assert training_run.results["thermal_autoencoder"]["roc_auc"] > 0.9


@pytest.fixture(scope="module")
def thermal(trained_settings):
    s = trained_settings
    detector = ThermalAnomalyDetector().load(s.thermal_model_path, s.thermal_calibration_path)
    _, _, X_test, y_test = get_thermal_partitions(s.thermal_dir)
    return detector, X_test, y_test


def test_thermal_single_image_score_equals_batch_score(thermal):
    """Regression: a single image used to always score 1.0 (divided by batch max)."""
    detector, X_test, _ = thermal
    single = np.array([detector.predict_score(X_test[i : i + 1])[0] for i in range(5)])
    np.testing.assert_allclose(single, detector.predict_score(X_test)[:5], rtol=1e-5)
    assert not np.allclose(single, 1.0)


def test_thermal_anomalies_score_higher_than_normal(thermal):
    detector, X_test, y_test = thermal
    scores = detector.predict_score(X_test)
    assert scores[y_test == 1].mean() > scores[y_test == 0].mean()


def test_thermal_save_load_roundtrip(thermal, tmp_path):
    detector, X_test, _ = thermal
    detector.save(tmp_path / "m.keras", tmp_path / "c.json")
    restored = ThermalAnomalyDetector().load(tmp_path / "m.keras", tmp_path / "c.json")
    np.testing.assert_allclose(
        restored.predict_score(X_test), detector.predict_score(X_test), rtol=1e-5
    )


def test_cli_entrypoint(monkeypatch, tmp_path):
    """The console script wires settings + logging and runs the pipeline."""
    calls = {}

    def fake_run(settings, epochs, make_figures):
        calls.update(epochs=epochs, make_figures=make_figures)
        return {}

    monkeypatch.setenv("IOT_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setattr("iot_anomaly.training.pipeline.run_pipeline", fake_run)
    from iot_anomaly.config import get_settings

    get_settings.cache_clear()
    try:
        main(["--epochs", "2", "--no-figures"])
    finally:
        get_settings.cache_clear()
    assert calls == {"epochs": 2, "make_figures": False}
