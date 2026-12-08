import pytest
from iot_anomaly.fusion import fusion_score, validate_weights

class TestFusion:
    def test_default_weights(self):
        result = fusion_score(0.1, 0.2)
        assert result["global_score"] == pytest.approx(0.15)
        assert result["classification"] == "normal"
        assert not result["is_anomaly"]

    def test_anomaly_detection(self):
        result = fusion_score(0.9, 0.8)
        assert result["is_anomaly"]
        assert result["classification"] == "anomaly"

    def test_custom_weights(self):
        result = fusion_score(0.8, 0.2, sensor_weight=0.7, thermal_weight=0.3)
        assert result["global_score"] == pytest.approx(0.7 * 0.8 + 0.3 * 0.2)

    def test_explanation_present(self):
        result = fusion_score(0.3, 0.4)
        assert "explanación" in result["explanation"] or "contribución" in result["explanation"]
        # Actually in Spanish
        assert len(result["explanation"]) > 10

    def test_validate_weights_valid(self):
        validate_weights(0.5, 0.5)

    def test_validate_weights_invalid_sum(self):
        with pytest.raises(ValueError):
            validate_weights(0.8, 0.8)

    def test_validate_weights_out_of_range(self):
        with pytest.raises(ValueError):
            validate_weights(-0.1, 1.1)
