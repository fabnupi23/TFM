import numpy as np
import pytest
from iot_anomaly.models.thermal import ThermalAnomalyDetector

class TestThermalModel:
    @pytest.fixture
    def small_data(self):
        return np.random.rand(10, 32, 32, 1).astype(np.float32)

    def test_build(self):
        detector = ThermalAnomalyDetector()
        detector.build()
        assert detector.model is not None
        assert detector.model.input_shape[1:] == (32, 32, 1)
        assert detector.model.output_shape[1:] == (32, 32, 1)

    def test_reconstruct(self, small_data):
        detector = ThermalAnomalyDetector()
        detector.build()
        pred = detector.reconstruct(small_data)
        assert pred.shape == small_data.shape

    def test_predict_score(self, small_data):
        detector = ThermalAnomalyDetector()
        detector.build()
        scores, errors = detector.predict_score(small_data)
        assert scores.shape[0] == 10
        assert errors.shape[0] == 10
        assert np.all(scores >= 0) and np.all(scores <= 1)
