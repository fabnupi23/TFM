import joblib
import numpy as np
import pytest

from iot_anomaly.data.sensor import features_and_labels, generate_sensor_data, split_sensor_data
from iot_anomaly.exceptions import ModelNotFittedError, ModelNotFoundError
from iot_anomaly.models.sensor import BaselineZScore, SensorAnomalyDetector

DETECTORS = [SensorAnomalyDetector, BaselineZScore]


@pytest.fixture(scope="module")
def sensor_split():
    df = generate_sensor_data(2000, seed=11)
    train, val, test = split_sensor_data(df)
    X_train, y_train = features_and_labels(train)
    X_val, y_val = features_and_labels(val)
    X_test, y_test = features_and_labels(test)
    return X_train[y_train == 0], X_val[y_val == 0], X_test, y_test


@pytest.fixture(params=DETECTORS, ids=lambda c: c.name)
def fitted(request, sensor_split):
    X_train_n, X_val_n, _, _ = sensor_split
    return request.param().fit(X_train_n, X_val_n)


def test_detects_anomalies_better_than_chance(fitted, sensor_split):
    _, _, X_test, y_test = sensor_split
    metrics = fitted.evaluate(X_test, y_test)
    assert metrics["roc_auc"] > 0.9
    assert metrics["precision"] > 0.5
    assert metrics["model"] == fitted.name
    assert metrics["n_samples"] == len(y_test)


def test_predict_agrees_with_raw_threshold(fitted, sensor_split):
    _, _, X_test, _ = sensor_split
    labels, scores = fitted.predict(X_test)
    np.testing.assert_array_equal(labels, (fitted.raw_score(X_test) > fitted.threshold).astype(int))
    assert ((scores >= 0) & (scores <= 1)).all()


def test_single_sample_score_equals_batch_score(fitted, sensor_split):
    """Regression for the batch-max normalisation bug (z-score baseline)."""
    _, _, X_test, _ = sensor_split
    np.testing.assert_allclose(fitted.predict_score(X_test[:1]), fitted.predict_score(X_test)[:1])


def test_save_load_roundtrip(fitted, sensor_split, tmp_path):
    _, _, X_test, _ = sensor_split
    path = tmp_path / "model.joblib"
    fitted.save(path)
    restored = type(fitted)().load(path)
    np.testing.assert_allclose(restored.predict_score(X_test), fitted.predict_score(X_test))
    assert restored.calibrator == fitted.calibrator


@pytest.mark.parametrize("cls", DETECTORS)
def test_unfitted_detector_raises(cls):
    with pytest.raises(ModelNotFittedError):
        cls().predict_score(np.zeros((1, 5)))
    with pytest.raises(ModelNotFittedError):
        _ = cls().threshold


def test_load_missing_artifact_raises(tmp_path):
    with pytest.raises(ModelNotFoundError, match="not found"):
        SensorAnomalyDetector().load(tmp_path / "missing.joblib")


def test_load_incompatible_artifact_raises(tmp_path, sensor_split):
    path = tmp_path / "old.joblib"
    joblib.dump({"model": None, "threshold": 0.1}, path)  # v1 format
    with pytest.raises(ModelNotFoundError, match="Incompatible"):
        SensorAnomalyDetector().load(path)

    X_train_n, X_val_n, _, _ = sensor_split
    BaselineZScore().fit(X_train_n, X_val_n).save(path)
    with pytest.raises(ModelNotFoundError, match="Incompatible"):
        SensorAnomalyDetector().load(path)
