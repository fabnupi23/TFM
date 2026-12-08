import pytest
from iot_anomaly.data.sensor import (
    generate_sensor_data, validate_sensor_data, split_sensor_data,
    preprocess_sensor_data, SENSOR_COLUMNS,
)

class TestSensorData:
    def test_generate_default(self):
        df = generate_sensor_data()
        assert len(df) >= 5000
        assert all(c in df.columns for c in SENSOR_COLUMNS + ["label"])
        assert df["label"].sum() > 0

    def test_anomaly_ratio(self):
        df = generate_sensor_data(1000, anomaly_ratio=0.1)
        ratio = df["label"].mean()
        assert 0.05 <= ratio <= 0.15

    def test_validate_valid(self):
        df = generate_sensor_data(100)
        assert validate_sensor_data(df) is True

    def test_validate_missing_column(self):
        import pandas as pd
        df = pd.DataFrame({"a": [1]})
        with pytest.raises(ValueError):
            validate_sensor_data(df)

    def test_split(self):
        df = generate_sensor_data(500)
        train, val, test = split_sensor_data(df)
        assert len(train) > 0
        assert len(val) > 0
        assert len(test) > 0
        assert len(train) + len(val) + len(test) == len(df)

    def test_preprocess(self):
        df = generate_sensor_data(100)
        X, y, scaler = preprocess_sensor_data(df)
        assert X.shape[1] == 5
        assert len(y) == 100
        assert abs(X.mean()) < 1e-10
