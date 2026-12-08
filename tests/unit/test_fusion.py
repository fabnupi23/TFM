import pytest

from iot_anomaly.fusion import fuse_scores, validate_weights


def test_weighted_average():
    result = fuse_scores(0.8, 0.2, sensor_weight=0.75, thermal_weight=0.25)
    assert result.global_score == pytest.approx(0.65)
    assert result.is_anomaly
    assert result.classification == "anomaly"
    assert result.dominant_modality == "sensor"


def test_normal_when_both_modalities_are_low():
    result = fuse_scores(0.1, 0.2)
    assert not result.is_anomaly
    assert result.classification == "normal"
    assert result.dominant_modality == "thermal"
    assert "Normal operation" in result.explanation


def test_threshold_is_inclusive():
    assert fuse_scores(0.5, 0.5, global_threshold=0.5).is_anomaly


def test_custom_threshold():
    assert not fuse_scores(0.7, 0.7, global_threshold=0.8).is_anomaly


def test_zero_scores_do_not_divide_by_zero():
    result = fuse_scores(0.0, 0.0)
    assert result.global_score == 0.0
    assert "0.0%" in result.explanation


def test_to_dict_contains_classification():
    data = fuse_scores(0.9, 0.9).to_dict()
    assert data["classification"] == "anomaly"
    assert set(data) >= {"global_score", "explanation", "dominant_modality"}


@pytest.mark.parametrize(("sw", "tw"), [(0.6, 0.6), (-0.1, 1.1), (1.5, -0.5), (0.2, 0.3)])
def test_invalid_weights(sw, tw):
    with pytest.raises(ValueError):
        validate_weights(sw, tw)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sensor_score": 1.2, "thermal_score": 0.1},
        {"sensor_score": 0.1, "thermal_score": -0.1},
        {"sensor_score": 0.1, "thermal_score": 0.1, "global_threshold": 2},
    ],
)
def test_invalid_scores_or_threshold(kwargs):
    with pytest.raises(ValueError):
        fuse_scores(**kwargs)
