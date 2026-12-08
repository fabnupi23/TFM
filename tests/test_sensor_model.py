import numpy as np
import pytest
from iot_anomaly.models.sensor import SensorAnomalyDetector, BaselineZScore

class TestSensorModel:
    @pytest.fixture
    def normal_data(self):
        rng = np.random.default_rng(42)
        return rng.normal(0, 1, (200, 5))

    def test_isolation_forest_fit_predict(self, normal_data):
        detector = SensorAnomalyDetector()
        detector.fit(normal_data)
        scores = detector.predict_score(normal_data)
        assert scores.shape[0] == 200
        assert 0 <= scores.min() <= scores.max() <= 1

    def test_isolation_forest_threshold(self, normal_data):
        detector = SensorAnomalyDetector()
        detector.fit(normal_data)
        assert detector.threshold is not None

    def test_baseline_fit_predict(self, normal_data):
        baseline = BaselineZScore()
        baseline.fit(normal_data)
        scores = baseline.predict_score(normal_data)
        assert scores.shape[0] == 200
        assert 0 <= scores.min() <= scores.max() <= 1
