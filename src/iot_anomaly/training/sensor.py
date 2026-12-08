"""Train and evaluate the sensor detectors (Isolation Forest + z-score baseline)."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from iot_anomaly import visualization as viz
from iot_anomaly.config import NORMAL_LABEL, Settings
from iot_anomaly.data.sensor import (
    features_and_labels,
    generate_sensor_data,
    save_sensor_data,
    split_sensor_data,
)
from iot_anomaly.evaluation import save_metrics
from iot_anomaly.models.sensor import BaselineZScore, SensorAnomalyDetector

logger = logging.getLogger(__name__)

CLASS_NAMES = ["Normal", "Anomalía"]


def train_sensor_models(
    settings: Settings, n_samples: int = 5500, make_figures: bool = True
) -> dict[str, dict[str, Any]]:
    """Generate data, fit both detectors on normal data, evaluate on the test split.

    Returns:
        ``{"isolation_forest": metrics, "baseline_zscore": metrics}``
    """
    settings.ensure_dirs()
    df = generate_sensor_data(n_samples=n_samples, seed=settings.random_seed)
    save_sensor_data(df, settings.raw_dir / "sensor_data.csv")

    train_df, val_df, test_df = split_sensor_data(df)
    X_train, y_train = features_and_labels(train_df)
    X_val, y_val = features_and_labels(val_df)
    X_test, y_test = features_and_labels(test_df)
    X_train_normal = X_train[y_train == NORMAL_LABEL]
    X_val_normal = X_val[y_val == NORMAL_LABEL]
    logger.info(
        "Sensor split: train=%d (normal=%d) val=%d (normal=%d) test=%d (anomalies=%d)",
        len(X_train),
        len(X_train_normal),
        len(X_val),
        len(X_val_normal),
        len(X_test),
        int(y_test.sum()),
    )

    iso = SensorAnomalyDetector(
        threshold_percentile=settings.threshold_percentile, random_state=settings.random_seed
    ).fit(X_train_normal, X_val_normal)
    iso.save(settings.sensor_model_path)
    baseline = BaselineZScore(threshold_percentile=settings.threshold_percentile).fit(
        X_train_normal, X_val_normal
    )
    baseline.save(settings.baseline_model_path)

    results: dict[str, dict[str, Any]] = {}
    for detector in (iso, baseline):
        metrics = detector.evaluate(X_test, y_test)
        save_metrics(detector.name, metrics, settings.metrics_dir)
        results[detector.name] = metrics
        logger.info(
            "%s: F1=%.3f precision=%.3f recall=%.3f ROC-AUC=%.3f",
            detector.name,
            metrics["f1"],
            metrics["precision"],
            metrics["recall"],
            metrics["roc_auc"],
        )

    save_metrics("comparison", results, settings.metrics_dir)

    if make_figures:
        out = settings.figures_dir
        _, iso_scores = iso.predict(X_test)
        viz.plot_sensor_timeseries(out, df)
        viz.plot_confusion_matrix(
            out,
            np.array(results[iso.name]["confusion_matrix"]),
            CLASS_NAMES,
            name="sensor_confusion_matrix.png",
            title="Isolation Forest - Matriz de confusión",
        )
        viz.plot_confusion_matrix(
            out,
            np.array(results[baseline.name]["confusion_matrix"]),
            CLASS_NAMES,
            name="baseline_confusion_matrix.png",
            title="Baseline Z-Score - Matriz de confusión",
        )
        viz.plot_score_distribution(
            out,
            iso_scores[y_test == 0],
            iso_scores[y_test == 1],
            name="sensor_score_distribution.png",
        )
        viz.plot_anomalies_over_time(out, y_test, iso_scores, name="sensor_anomalies_over_time.png")
        viz.plot_comparison_variables(out, X_test, y_test, name="sensor_comparison_variables.png")
        viz.plot_sensor_comparison_histogram(out, X_test, y_test, name="sensor_histograms.png")
        viz.plot_roc_pr_curves(out, y_test, iso_scores, name="sensor_roc_pr_curves.png")

    return results
