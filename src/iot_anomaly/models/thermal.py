"""Convolutional autoencoder for thermal images."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from iot_anomaly.data.thermal import IMAGE_SIZE
from iot_anomaly.exceptions import ModelNotFittedError, ModelNotFoundError
from iot_anomaly.models.base import CalibratedDetector, ScoreCalibrator

logger = logging.getLogger(__name__)

INPUT_SHAPE = (IMAGE_SIZE, IMAGE_SIZE, 1)


def build_autoencoder(input_shape: tuple[int, int, int] = INPUT_SHAPE) -> keras.Model:
    """Small convolutional autoencoder (32x32 -> 8x8x8 bottleneck -> 32x32)."""
    model = keras.Sequential(
        [
            layers.Input(shape=input_shape),
            layers.Conv2D(16, 3, activation="relu", padding="same"),
            layers.MaxPooling2D(2, padding="same"),
            layers.Conv2D(8, 3, activation="relu", padding="same"),
            layers.MaxPooling2D(2, padding="same"),
            layers.Conv2D(8, 3, activation="relu", padding="same"),
            layers.UpSampling2D(2),
            layers.Conv2D(8, 3, activation="relu", padding="same"),
            layers.UpSampling2D(2),
            layers.Conv2D(16, 3, activation="relu", padding="same"),
            layers.Conv2D(1, 3, activation="sigmoid", padding="same"),
        ]
    )
    model.compile(optimizer="adam", loss="mse")
    return model


class ThermalAnomalyDetector(CalibratedDetector):
    """Reconstruction-error detector: normal images are reconstructed well."""

    name = "thermal_autoencoder"

    def __init__(self, threshold_percentile: float = 99.0, random_state: int = 42) -> None:
        super().__init__(threshold_percentile)
        self.random_state = random_state
        self.model: keras.Model | None = None
        self.history: keras.callbacks.History | None = None

    def _require_model(self) -> keras.Model:
        if self.model is None:
            raise ModelNotFittedError(f"{self.name} must be fitted or loaded before use")
        return self.model

    def fit(
        self,
        X_train: np.ndarray,
        X_val: np.ndarray,
        epochs: int = 15,
        batch_size: int = 16,
        verbose: int = 0,
    ) -> ThermalAnomalyDetector:
        """Train on normal images; calibrate the threshold on normal validation images."""
        keras.utils.set_random_seed(self.random_state)
        self.model = build_autoencoder()
        early_stop = keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True
        )
        self.history = self.model.fit(
            X_train,
            X_train,
            validation_data=(X_val, X_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stop],
            verbose=verbose,
        )
        calibrator = self.calibrate(X_val)
        logger.info(
            "%s fitted: threshold=%.6f (p%.1f)",
            self.name,
            calibrator.threshold,
            calibrator.percentile,
        )
        return self

    def reconstruct(self, X: np.ndarray) -> np.ndarray:
        model = self._require_model()
        return np.asarray(model(tf.convert_to_tensor(X, dtype=tf.float32), training=False))

    def reconstruction_error(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return per-image MSE and the reconstructions."""
        X_pred = self.reconstruct(X)
        errors = np.mean(np.square(np.asarray(X, dtype=np.float32) - X_pred), axis=(1, 2, 3))
        return errors.astype(np.float64), X_pred

    def raw_score(self, X: np.ndarray) -> np.ndarray:
        errors, _ = self.reconstruction_error(X)
        return errors

    def save(self, model_path: Path, calibration_path: Path) -> None:
        model = self._require_model()
        calibrator = self._require_calibrator()
        model_path.parent.mkdir(parents=True, exist_ok=True)
        model.save(model_path)
        calibration_path.write_text(json.dumps(calibrator.to_dict(), indent=2), encoding="utf-8")
        logger.info("Saved %s to %s", self.name, model_path)

    def load(self, model_path: Path, calibration_path: Path) -> ThermalAnomalyDetector:
        for path in (model_path, calibration_path):
            if not path.exists():
                raise ModelNotFoundError(f"Model artifact not found: {path}")
        self.model = keras.models.load_model(model_path)
        data: dict[str, Any] = json.loads(calibration_path.read_text(encoding="utf-8"))
        self.calibrator = ScoreCalibrator.from_dict(data)
        logger.info("Loaded %s from %s", self.name, model_path)
        return self
