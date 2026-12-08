"""Shared building blocks for the anomaly detectors.

Score calibration
-----------------
Each detector produces a *raw* anomaly score (higher = more anomalous) whose
scale is model-specific (isolation depth, max |z|, reconstruction MSE). To make
scores comparable and fusable, they are mapped to ``[0, 1]`` with a logistic
function centred on a calibrated threshold:

    threshold = percentile_p(raw scores of NORMAL validation samples)
    scale     = std(raw scores of NORMAL validation samples)
    score     = 1 / (1 + exp(-(raw - threshold) / scale))

Properties:

* ``score == 0.5`` exactly at the threshold, so ``score > 0.5`` <=> ``raw > threshold``;
* the score of a sample does **not** depend on the other samples of the batch
  (the original implementation divided by the batch maximum, which made every
  single uploaded image score 1.0);
* the expected false-positive rate on normal data is ``1 - p/100``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from iot_anomaly.evaluation import classification_metrics, single_sample_latency_ms
from iot_anomaly.exceptions import ModelNotFittedError

_MIN_SCALE = 1e-12


@dataclass(frozen=True)
class ScoreCalibrator:
    """Maps raw anomaly scores to ``[0, 1]`` with the threshold at 0.5."""

    threshold: float
    scale: float
    percentile: float

    @classmethod
    def fit(cls, normal_raw_scores: np.ndarray, percentile: float) -> ScoreCalibrator:
        raw = np.asarray(normal_raw_scores, dtype=np.float64)
        if raw.size < 2:
            raise ValueError("At least two normal samples are required for calibration")
        threshold = float(np.percentile(raw, percentile))
        scale = max(float(np.std(raw)), _MIN_SCALE)
        return cls(threshold=threshold, scale=scale, percentile=percentile)

    def transform(self, raw_scores: np.ndarray) -> np.ndarray:
        z = (np.asarray(raw_scores, dtype=np.float64) - self.threshold) / self.scale
        return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ScoreCalibrator:
        return cls(
            threshold=float(data["threshold"]),
            scale=float(data["scale"]),
            percentile=float(data["percentile"]),
        )


class CalibratedDetector(ABC):
    """Template for detectors that expose calibrated ``[0, 1]`` anomaly scores."""

    name: str = "detector"

    def __init__(self, threshold_percentile: float = 99.0) -> None:
        self.threshold_percentile = threshold_percentile
        self.calibrator: ScoreCalibrator | None = None

    @abstractmethod
    def raw_score(self, X: np.ndarray) -> np.ndarray:
        """Model-specific anomaly score (higher = more anomalous)."""

    def calibrate(self, X_normal: np.ndarray) -> ScoreCalibrator:
        """Fit the decision threshold on *normal* (ideally held-out) samples."""
        self.calibrator = ScoreCalibrator.fit(self.raw_score(X_normal), self.threshold_percentile)
        return self.calibrator

    @property
    def is_fitted(self) -> bool:
        return self.calibrator is not None

    @property
    def threshold(self) -> float:
        return self._require_calibrator().threshold

    def _require_calibrator(self) -> ScoreCalibrator:
        if self.calibrator is None:
            raise ModelNotFittedError(f"{self.name} must be fitted or loaded before use")
        return self.calibrator

    def predict_score(self, X: np.ndarray) -> np.ndarray:
        """Calibrated anomaly score in ``[0, 1]`` (batch-independent)."""
        return self._require_calibrator().transform(self.raw_score(X))

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(labels, scores)``; label 1 means anomaly."""
        scores = self.predict_score(X)
        return (scores > 0.5).astype(np.int64), scores

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict[str, Any]:
        labels, scores = self.predict(X)
        metrics = classification_metrics(y, labels, scores)
        calibrator = self._require_calibrator()
        metrics.update(
            model=self.name,
            threshold_raw=calibrator.threshold,
            threshold_percentile=calibrator.percentile,
            avg_latency_ms=single_sample_latency_ms(self.predict_score, X),
        )
        return metrics
