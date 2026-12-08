import numpy as np
import pandas as pd
import pytest

from iot_anomaly.data.sensor import (
    SENSOR_COLUMNS,
    features_and_labels,
    generate_sensor_data,
    load_sensor_data,
    save_sensor_data,
    split_sensor_data,
    validate_sensor_data,
)
from iot_anomaly.exceptions import DataValidationError


def test_generates_requested_size_and_anomaly_ratio():
    df = generate_sensor_data(n_samples=1000, anomaly_ratio=0.1, seed=1)
    assert len(df) == 1000
    assert df["label"].sum() == 100
    assert list(df.columns) == [*SENSOR_COLUMNS, "label"]


def test_generation_is_deterministic_for_a_seed():
    pd.testing.assert_frame_equal(
        generate_sensor_data(500, seed=7), generate_sensor_data(500, seed=7)
    )
    assert not generate_sensor_data(500, seed=7).equals(generate_sensor_data(500, seed=8))


def test_invalid_anomaly_ratio_is_rejected():
    with pytest.raises(ValueError, match="anomaly_ratio"):
        generate_sensor_data(100, anomaly_ratio=1.0)


def test_anomalies_deviate_from_normal_operation():
    df = generate_sensor_data(2000, seed=3)
    normal = df[df.label == 0][SENSOR_COLUMNS]
    anomalies = df[df.label == 1][SENSOR_COLUMNS]
    z = ((anomalies - normal.mean()) / normal.std()).abs().max(axis=1)
    assert (z > 2).mean() > 0.9


def test_validate_detects_missing_and_non_numeric_columns():
    df = generate_sensor_data(50, seed=0)
    with pytest.raises(DataValidationError, match="Missing columns"):
        validate_sensor_data(df.drop(columns=["rpm"]))
    with pytest.raises(DataValidationError, match="Non-numeric"):
        validate_sensor_data(df.assign(rpm="fast"))
    validate_sensor_data(df.drop(columns=["label"]), require_label=False)


def test_features_and_labels_imputes_missing_values_with_median():
    df = generate_sensor_data(50, seed=0)
    df.loc[0, "temperature"] = np.nan
    X, y = features_and_labels(df)
    assert X.shape == (50, 5) and y.shape == (50,)
    assert not np.isnan(X).any()
    assert X[0, 0] == pytest.approx(df["temperature"].median())


def test_split_is_sequential_and_complete():
    df = generate_sensor_data(1000, seed=0)
    train, val, test = split_sensor_data(df, 0.6, 0.2)
    assert (len(train), len(val), len(test)) == (600, 200, 200)
    assert pd.concat([train, val, test]).index.equals(df.index)


@pytest.mark.parametrize(("train", "val"), [(0, 0.2), (0.6, 0), (0.8, 0.2)])
def test_split_rejects_invalid_ratios(train, val):
    with pytest.raises(ValueError):
        split_sensor_data(generate_sensor_data(100), train, val)


def test_csv_roundtrip(tmp_path):
    df = generate_sensor_data(100, seed=0)
    path = tmp_path / "nested" / "sensor.csv"
    save_sensor_data(df, path)
    pd.testing.assert_frame_equal(load_sensor_data(path), df)
