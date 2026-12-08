import numpy as np
import pytest

from iot_anomaly.models.base import ScoreCalibrator


def test_threshold_maps_to_one_half(rng):
    raw = rng.normal(10, 2, 1000)
    cal = ScoreCalibrator.fit(raw, percentile=99)
    assert cal.threshold == pytest.approx(np.percentile(raw, 99))
    assert cal.transform(np.array([cal.threshold]))[0] == pytest.approx(0.5)


def test_scores_are_monotonic_and_bounded(rng):
    cal = ScoreCalibrator.fit(rng.normal(0, 1, 500), percentile=95)
    raw = np.linspace(-1e6, 1e6, 101)
    scores = cal.transform(raw)
    assert np.all(np.diff(scores) >= 0)
    assert scores.min() >= 0 and scores.max() <= 1
    assert np.isfinite(scores).all()


def test_expected_false_positive_rate_on_normal_data(rng):
    normal = rng.normal(0, 1, 20_000)
    cal = ScoreCalibrator.fit(normal[:10_000], percentile=99)
    fpr = np.mean(cal.transform(normal[10_000:]) > 0.5)
    assert fpr == pytest.approx(0.01, abs=0.005)


def test_score_of_a_sample_does_not_depend_on_the_batch(rng):
    """Regression: the original code divided by the batch maximum."""
    cal = ScoreCalibrator.fit(rng.normal(0, 1, 200), percentile=99)
    batch = rng.normal(0, 3, 50)
    np.testing.assert_allclose(cal.transform(batch[:1]), cal.transform(batch)[:1])


def test_constant_scores_do_not_divide_by_zero():
    cal = ScoreCalibrator.fit(np.ones(10), percentile=99)
    assert cal.scale > 0
    assert cal.transform(np.array([2.0]))[0] == pytest.approx(1.0)


def test_requires_at_least_two_samples():
    with pytest.raises(ValueError, match="two normal samples"):
        ScoreCalibrator.fit(np.array([1.0]), percentile=99)


def test_dict_roundtrip(rng):
    cal = ScoreCalibrator.fit(rng.normal(0, 1, 100), percentile=97.5)
    assert ScoreCalibrator.from_dict(cal.to_dict()) == cal
