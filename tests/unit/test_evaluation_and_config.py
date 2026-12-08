import numpy as np
import pytest
from pydantic import ValidationError

from iot_anomaly.config import Settings
from iot_anomaly.evaluation import (
    classification_metrics,
    load_metrics,
    save_metrics,
    single_sample_latency_ms,
)


def test_classification_metrics_known_values():
    y_true = np.array([0, 0, 0, 0, 1, 1])
    y_pred = np.array([0, 0, 0, 1, 1, 0])
    scores = np.array([0.1, 0.2, 0.3, 0.6, 0.9, 0.4])
    m = classification_metrics(y_true, y_pred, scores)
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (1, 1, 3, 1)
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(0.5)
    assert m["false_positive_rate"] == pytest.approx(0.25)
    assert m["roc_auc"] == pytest.approx(0.875)
    assert m["confusion_matrix"] == [[3, 1], [1, 1]]


def test_auc_is_none_with_a_single_class():
    m = classification_metrics(np.zeros(4), np.zeros(4), np.full(4, 0.1))
    assert m["roc_auc"] is None and m["pr_auc"] is None
    assert m["false_positive_rate"] == 0.0


def test_metrics_roundtrip(tmp_path):
    save_metrics("model", {"f1": 0.5, "confusion_matrix": [[1, 0], [0, 1]]}, tmp_path)
    assert load_metrics("model", tmp_path) == {"f1": 0.5, "confusion_matrix": [[1, 0], [0, 1]]}
    assert (tmp_path / "model.csv").exists()
    assert load_metrics("missing", tmp_path) is None


def test_latency_is_positive():
    assert single_sample_latency_ms(lambda x: x.sum(), np.ones((3, 2)), runs=5) > 0


def test_settings_from_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("IOT_DATA_DIR", str(tmp_path / "d"))
    monkeypatch.setenv("IOT_THRESHOLD_PERCENTILE", "95")
    monkeypatch.setenv("IOT_API_KEY", "secret-key-123")
    s = Settings(_env_file=None)
    assert s.raw_dir == tmp_path / "d" / "raw"
    assert s.database_path == tmp_path / "d" / "predictions.db"
    assert s.threshold_percentile == 95
    assert s.api_key is not None and s.api_key.get_secret_value() == "secret-key-123"
    assert "secret-key-123" not in repr(s)


@pytest.mark.parametrize("blank", ["", "   "])
def test_blank_api_key_disables_admin_endpoints(monkeypatch, blank):
    monkeypatch.setenv("IOT_API_KEY", blank)
    assert Settings(_env_file=None).api_key is None


def test_short_api_key_is_rejected(monkeypatch):
    monkeypatch.setenv("IOT_API_KEY", "short")
    with pytest.raises(ValidationError, match="at least 12"):
        Settings(_env_file=None)


@pytest.mark.parametrize("value", ["50", "100", "-1"])
def test_settings_reject_invalid_percentile(monkeypatch, value):
    monkeypatch.setenv("IOT_THRESHOLD_PERCENTILE", value)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_ensure_dirs_creates_everything(settings):
    for path in (settings.raw_dir, settings.models_dir, settings.figures_dir, settings.logs_dir):
        assert path.is_dir()
    assert (settings.thermal_dir / "test_anomaly").is_dir()
