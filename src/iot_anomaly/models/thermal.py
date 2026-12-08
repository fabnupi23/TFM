import numpy as np
import json
import time
import logging
from pathlib import Path
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from iot_anomaly.config import RANDOM_SEED, MODELS_DIR, ensure_dirs

tf.random.set_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

logger = logging.getLogger(__name__)

def build_autoencoder(input_shape=(32, 32, 1)):
    model = keras.Sequential([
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
    ])
    model.compile(optimizer="adam", loss="mse")
    return model

class ThermalAnomalyDetector:
    def __init__(self):
        self.model = None
        self.threshold = None
        self.history = None
        self.input_shape = (32, 32, 1)

    def build(self):
        self.model = build_autoencoder(self.input_shape)
        logger.info("Built thermal autoencoder")

    def fit(self, X_train, X_val, epochs=15, batch_size=16):
        if self.model is None:
            self.build()
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=5, restore_best_weights=True
            )
        ]
        self.history = self.model.fit(
            X_train, X_train,
            validation_data=(X_val, X_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1,
        )
        val_errors = np.mean(np.square(X_val - self.model.predict(X_val, verbose=0)), axis=(1, 2, 3))
        self.threshold = float(np.percentile(val_errors, 95))
        logger.info(f"Trained autoencoder, threshold={self.threshold:.6f}")
        return self.history

    def reconstruct(self, X):
        return self.model.predict(X, verbose=0)

    def reconstruction_error(self, X):
        X_pred = self.reconstruct(X)
        errors = np.mean(np.square(X - X_pred), axis=(1, 2, 3))
        return errors, X_pred

    def predict_score(self, X):
        errors, _ = self.reconstruction_error(X)
        normalized = errors / (errors.max() + 1e-10)
        return np.clip(normalized, 0, 1), errors

    def predict(self, X):
        scores, errors = self.predict_score(X)
        predictions = (scores > 0.5).astype(int)
        return predictions, scores, errors

    def evaluate(self, X_test, y_test):
        predictions, scores, errors = self.predict(X_test)
        from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                                     roc_auc_score, confusion_matrix, average_precision_score)
        metrics = {}
        metrics["accuracy"] = float(accuracy_score(y_test, predictions))
        metrics["precision"] = float(precision_score(y_test, predictions, zero_division=0))
        metrics["recall"] = float(recall_score(y_test, predictions, zero_division=0))
        metrics["f1"] = float(f1_score(y_test, predictions, zero_division=0))
        cm = confusion_matrix(y_test, predictions)
        metrics["confusion_matrix"] = cm.tolist()
        tn, fp, fn, tp = cm.ravel()
        metrics["false_positive_rate"] = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_test, scores))
        except Exception:
            metrics["roc_auc"] = None
        try:
            metrics["pr_auc"] = float(average_precision_score(y_test, scores))
        except Exception:
            metrics["pr_auc"] = None
        metrics["mean_reconstruction_error"] = float(np.mean(errors))
        metrics["threshold"] = self.threshold

        latencies = []
        for _ in range(50):
            t0 = time.perf_counter()
            _ = self.predict_score(X_test[:1])
            latencies.append(time.perf_counter() - t0)
        metrics["avg_latency_ms"] = float(np.mean(latencies) * 1000)

        return metrics

    def save(self, model_path=None, threshold_path=None):
        if model_path is None:
            model_path = MODELS_DIR / "thermal_model.keras"
        if threshold_path is None:
            threshold_path = MODELS_DIR / "thermal_threshold.json"
        ensure_dirs()
        self.model.save(model_path)
        with open(threshold_path, "w") as f:
            json.dump({"threshold": self.threshold}, f)
        logger.info(f"Saved thermal model to {model_path}")

    def load(self, model_path=None, threshold_path=None):
        if model_path is None:
            model_path = MODELS_DIR / "thermal_model.keras"
        if threshold_path is None:
            threshold_path = MODELS_DIR / "thermal_threshold.json"
        self.model = keras.models.load_model(model_path)
        with open(threshold_path) as f:
            data = json.load(f)
        self.threshold = data["threshold"]
        logger.info(f"Loaded thermal model from {model_path}")
