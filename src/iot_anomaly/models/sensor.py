import numpy as np
import joblib
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, average_precision_score)
from iot_anomaly.config import RANDOM_SEED, MODELS_DIR, PROCESSED_DIR, ensure_dirs
import logging
import json
import time

logger = logging.getLogger(__name__)

class SensorAnomalyDetector:
    def __init__(self, contamination=0.05, random_state=RANDOM_SEED):
        self.model = IsolationForest(
            contamination=contamination,
            random_state=random_state,
            n_estimators=100,
            bootstrap=False,
        )
        self.threshold = None

    def fit(self, X_train_normal):
        self.model.fit(X_train_normal)
        train_scores = self.model.decision_function(X_train_normal)
        self.score_min = float(train_scores.min())
        self.score_max = float(train_scores.max())
        self.threshold = np.percentile(train_scores, 5)
        logger.info(f"Trained IsolationForest, threshold={self.threshold:.4f}, score_range=[{self.score_min:.4f}, {self.score_max:.4f}]")
        return self

    def set_threshold(self, threshold):
        self.threshold = threshold

    def decision_function(self, X):
        return self.model.decision_function(X)

    def predict(self, X):
        scores = self.decision_function(X)
        normalized = 1 - (scores - self.score_min) / (self.score_max - self.score_min + 1e-10)
        normalized = np.clip(normalized, 0, 1)
        predictions = (normalized > 0.5).astype(int)
        return predictions, normalized

    def predict_score(self, X):
        scores = self.decision_function(X)
        normalized = 1 - (scores - self.score_min) / (self.score_max - self.score_min + 1e-10)
        return np.clip(normalized, 0, 1)

    def evaluate(self, X_test, y_test):
        predictions, scores = self.predict(X_test)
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

        latencies = []
        for _ in range(100):
            t0 = time.perf_counter()
            _ = self.predict_score(X_test[:1])
            latencies.append(time.perf_counter() - t0)
        metrics["avg_latency_ms"] = float(np.mean(latencies) * 1000)

        return metrics

    def save(self, path=None):
        if path is None:
            path = MODELS_DIR / "sensor_model.joblib"
        ensure_dirs()
        joblib.dump({"model": self.model, "threshold": self.threshold,
                      "score_min": self.score_min, "score_max": self.score_max}, path)
        logger.info(f"Saved sensor model to {path}")

    def load(self, path=None):
        if path is None:
            path = MODELS_DIR / "sensor_model.joblib"
        data = joblib.load(path)
        self.model = data["model"]
        self.threshold = data["threshold"]
        self.score_min = data.get("score_min", -0.5)
        self.score_max = data.get("score_max", 0.5)
        logger.info(f"Loaded sensor model from {path}")


class BaselineZScore:
    def __init__(self):
        self.means = None
        self.stds = None
        self.threshold = None

    def fit(self, X_train_normal):
        self.means = np.mean(X_train_normal, axis=0)
        self.stds = np.std(X_train_normal, axis=0) + 1e-10
        scores = self.decision_function(X_train_normal)
        self.threshold = np.percentile(scores, 95)
        logger.info(f"BaselineZScore trained, threshold={self.threshold:.4f}")
        return self

    def decision_function(self, X):
        z = np.abs((X - self.means) / self.stds)
        return np.max(z, axis=1)

    def predict_score(self, X):
        scores = self.decision_function(X)
        normalized = scores / (scores.max() + 1e-10)
        return np.clip(normalized, 0, 1)

    def predict(self, X):
        scores = self.decision_function(X)
        normalized = self.predict_score(X)
        predictions = (scores > self.threshold).astype(int)
        return predictions, normalized

    def evaluate(self, X_test, y_test):
        predictions, scores = self.predict(X_test)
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
        latencies = []
        for _ in range(100):
            t0 = time.perf_counter()
            _ = self.predict_score(X_test[:1])
            latencies.append(time.perf_counter() - t0)
        metrics["avg_latency_ms"] = float(np.mean(latencies) * 1000)
        return metrics

    def save(self, path=None):
        if path is None:
            path = MODELS_DIR / "baseline_model.joblib"
        ensure_dirs()
        joblib.dump({"means": self.means, "stds": self.stds, "threshold": self.threshold}, path)
        logger.info(f"Saved baseline model to {path}")

    def load(self, path=None):
        if path is None:
            path = MODELS_DIR / "baseline_model.joblib"
        data = joblib.load(path)
        self.means = data["means"]
        self.stds = data["stds"]
        self.threshold = data["threshold"]
