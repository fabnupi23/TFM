"""Train and evaluate the thermal autoencoder."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from iot_anomaly import visualization as viz
from iot_anomaly.config import Settings
from iot_anomaly.data.thermal import generate_thermal_dataset, get_thermal_partitions
from iot_anomaly.evaluation import save_metrics
from iot_anomaly.models.thermal import ThermalAnomalyDetector

logger = logging.getLogger(__name__)


def train_thermal_model(
    settings: Settings,
    epochs: int = 15,
    counts: dict[str, int] | None = None,
    make_figures: bool = True,
) -> dict[str, Any]:
    """Generate thermal images, train the autoencoder on normal images and evaluate it."""
    settings.ensure_dirs()
    generate_thermal_dataset(settings.thermal_dir, seed=settings.random_seed, counts=counts)
    X_train, X_val, X_test, y_test = get_thermal_partitions(settings.thermal_dir)
    logger.info("Thermal data: train=%s val=%s test=%s", X_train.shape, X_val.shape, X_test.shape)

    detector = ThermalAnomalyDetector(
        threshold_percentile=settings.threshold_percentile, random_state=settings.random_seed
    ).fit(X_train, X_val, epochs=epochs)
    detector.save(settings.thermal_model_path, settings.thermal_calibration_path)

    metrics = detector.evaluate(X_test, y_test)
    test_errors, X_pred = detector.reconstruction_error(X_test)
    metrics["mean_reconstruction_error"] = float(np.mean(test_errors))
    save_metrics(detector.name, metrics, settings.metrics_dir)
    logger.info(
        "%s: F1=%.3f precision=%.3f recall=%.3f ROC-AUC=%.3f",
        detector.name,
        metrics["f1"],
        metrics["precision"],
        metrics["recall"],
        metrics["roc_auc"],
    )

    if make_figures:
        out = settings.figures_dir
        if detector.history is not None:
            viz.plot_training_history(out, detector.history, name="thermal_training_history.png")
        viz.plot_error_distribution(
            out,
            test_errors[y_test == 0],
            test_errors[y_test == 1],
            detector.threshold,
            name="thermal_error_distribution.png",
        )
        viz.plot_confusion_matrix(
            out,
            np.array(metrics["confusion_matrix"]),
            ["Normal", "Anomalía"],
            name="thermal_confusion_matrix.png",
            title="Autoencoder - Matriz de confusión",
        )
        # Show normal AND anomalous examples (the original only showed the first 5 = all normal).
        n_normal = int((y_test == 0).sum())
        idx = [0, 1, n_normal, n_normal + 1, n_normal + 2]
        idx = [i for i in idx if i < len(X_test)]
        viz.plot_reconstruction_examples(
            out,
            X_test[idx],
            X_pred[idx],
            y_test[idx],
            n=len(idx),
            name="thermal_reconstruction_examples.png",
        )
        scores = detector.predict_score(X_test)
        viz.plot_roc_pr_curves(out, y_test, scores, name="thermal_roc_pr_curves.png")

    return metrics
