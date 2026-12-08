"""Detectors for tabular sensor telemetry."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Self

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from iot_anomaly.exceptions import ModelNotFittedError, ModelNotFoundError
from iot_anomaly.models.base import CalibratedDetector, ScoreCalibrator

logger = logging.getLogger(__name__)

_ARTIFACT_VERSION = 2


class _ScaledDetector(CalibratedDetector):
    """Common persistence/scaling logic for the sensor detectors."""

    def __init__(self, threshold_percentile: float = 99.0) -> None:
        super().__init__(threshold_percentile)
        self.scaler: StandardScaler | None = None

    def _scale(self, X: np.ndarray) -> np.ndarray:
        if self.scaler is None:
            raise ModelNotFittedError(f"{self.name} must be fitted or loaded before use")
        scaled: np.ndarray = self.scaler.transform(np.asarray(X, dtype=np.float64))
        return scaled

    def fit(self, X_train_normal: np.ndarray, X_val_normal: np.ndarray) -> Self:
        """Fit on normal training data and calibrate the threshold on normal validation data."""
        self.scaler = StandardScaler().fit(X_train_normal)
        self._fit_model(self._scale(X_train_normal))
        calibrator = self.calibrate(X_val_normal)
        logger.info(
            "%s fitted: threshold=%.4f (p%.1f), scale=%.4f",
            self.name,
            calibrator.threshold,
            calibrator.percentile,
            calibrator.scale,
        )
        return self

    def _fit_model(self, X_scaled: np.ndarray) -> None:  # pragma: no cover - overridden
        raise NotImplementedError

    def _state(self) -> dict[str, Any]:  # pragma: no cover - overridden
        raise NotImplementedError

    def _restore(self, state: dict[str, Any]) -> None:  # pragma: no cover - overridden
        raise NotImplementedError

    def save(self, path: Path) -> None:
        calibrator = self._require_calibrator()
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "version": _ARTIFACT_VERSION,
                "name": self.name,
                "scaler": self.scaler,
                "calibrator": calibrator.to_dict(),
                **self._state(),
            },
            path,
        )
        logger.info("Saved %s to %s", self.name, path)

    def load(self, path: Path) -> Self:
        """Load a trained artifact. Only load files produced by this project (pickle)."""
        if not path.exists():
            raise ModelNotFoundError(f"Model artifact not found: {path}")
        data = joblib.load(path)
        if data.get("version") != _ARTIFACT_VERSION or data.get("name") != self.name:
            raise ModelNotFoundError(
                f"Incompatible artifact {path}; retrain with `iot-anomaly-train`"
            )
        self.scaler = data["scaler"]
        self.calibrator = ScoreCalibrator.from_dict(data["calibrator"])
        self._restore(data)
        logger.info("Loaded %s from %s", self.name, path)
        return self


class SensorAnomalyDetector(_ScaledDetector):
    """Isolation Forest trained only on normal operation (novelty detection)."""

    name = "isolation_forest"

    def __init__(
        self, threshold_percentile: float = 99.0, n_estimators: int = 100, random_state: int = 42
    ) -> None:
        super().__init__(threshold_percentile)
        self.model = IsolationForest(
            n_estimators=n_estimators, random_state=random_state, bootstrap=False
        )

    def _fit_model(self, X_scaled: np.ndarray) -> None:
        self.model.fit(X_scaled)

    def raw_score(self, X: np.ndarray) -> np.ndarray:
        # score_samples is higher for normal points -> negate.
        return np.asarray(-self.model.score_samples(self._scale(X)))

    def _state(self) -> dict[str, Any]:
        return {"model": self.model}

    def _restore(self, state: dict[str, Any]) -> None:
        self.model = state["model"]


class BaselineZScore(_ScaledDetector):
    """Baseline: maximum absolute z-score across the sensor channels."""

    name = "baseline_zscore"

    def _fit_model(self, X_scaled: np.ndarray) -> None:
        """Nothing to learn beyond the scaler (mean/std of normal data)."""

    def raw_score(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(np.max(np.abs(self._scale(X)), axis=1))

    def _state(self) -> dict[str, Any]:
        return {}

    def _restore(self, state: dict[str, Any]) -> None:
        """Stateless beyond the scaler."""
