"""Evaluation metrics and their persistence."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)


def classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray
) -> dict[str, Any]:
    """Threshold-dependent and threshold-independent metrics for a binary detector."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    has_both_classes = len(np.unique(y_true)) == 2
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "false_positive_rate": fp / (fp + tn) if (fp + tn) else 0.0,
        "confusion_matrix": cm.tolist(),
        "roc_auc": float(roc_auc_score(y_true, scores)) if has_both_classes else None,
        "pr_auc": float(average_precision_score(y_true, scores)) if has_both_classes else None,
        "n_samples": len(y_true),
        "n_anomalies": int(np.sum(y_true)),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def single_sample_latency_ms(
    fn: Callable[[np.ndarray], Any], X: np.ndarray, runs: int = 50
) -> float:
    """Mean wall-clock latency (ms) of ``fn`` on a single sample."""
    sample = X[:1]
    fn(sample)  # warm-up
    timings = []
    for _ in range(runs):
        start = time.perf_counter()
        fn(sample)
        timings.append(time.perf_counter() - start)
    return float(np.mean(timings) * 1000)


def save_metrics(name: str, metrics: dict[str, Any], metrics_dir: Path) -> None:
    """Persist metrics as ``<name>.json`` and a flat ``<name>.csv``."""
    metrics_dir.mkdir(parents=True, exist_ok=True)
    json_path = metrics_dir / f"{name}.json"
    json_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    flat = {k: (json.dumps(v) if isinstance(v, list | dict) else v) for k, v in metrics.items()}
    pd.DataFrame([flat]).to_csv(metrics_dir / f"{name}.csv", index=False)
    logger.info("Saved metrics to %s", json_path)


def load_metrics(name: str, metrics_dir: Path) -> dict[str, Any] | None:
    path = metrics_dir / f"{name}.json"
    if not path.exists():
        return None
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data
