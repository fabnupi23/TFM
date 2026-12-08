import logging
import numpy as np
from iot_anomaly.config import ensure_dirs
from iot_anomaly.data.thermal import generate_thermal_dataset, get_thermal_partitions
from iot_anomaly.models.thermal import ThermalAnomalyDetector
from iot_anomaly.evaluation import save_metrics
from iot_anomaly.visualization import (plot_training_history, plot_error_distribution,
                                plot_reconstruction_examples, plot_confusion_matrix,
                                plot_roc_pr_curves)

logger = logging.getLogger(__name__)

def train():
    ensure_dirs()
    logger.info("=== Starting thermal model training ===")

    generate_thermal_dataset()
    X_train, X_val, X_test, y_test = get_thermal_partitions()
    logger.info(f"Thermal data: train={X_train.shape}, val={X_val.shape}, test={X_test.shape}")

    detector = ThermalAnomalyDetector()
    history = detector.fit(X_train, X_val, epochs=15)
    detector.save()

    plot_training_history(history, name="thermal_training_history.png")

    val_errors, _ = detector.reconstruction_error(X_val)
    test_errors, X_pred = detector.reconstruction_error(X_test)

    normal_test_idx = np.where(y_test == 0)[0]
    anomaly_test_idx = np.where(y_test == 1)[0]
    plot_error_distribution(
        test_errors[normal_test_idx],
        test_errors[anomaly_test_idx],
        detector.threshold,
        name="thermal_error_distribution.png",
    )

    metrics = detector.evaluate(X_test, y_test)
    save_metrics("thermal_autoencoder", metrics)
    logger.info(f"Thermal metrics: {metrics}")

    plot_confusion_matrix(
        np.array(metrics["confusion_matrix"]),
        ["Normal", "Anomalía"],
        name="thermal_confusion_matrix.png",
        title="Autoencoder - Matriz de confusión",
    )

    n_show = min(5, len(X_test))
    indices = list(range(n_show))
    plot_reconstruction_examples(
        X_test[indices], X_pred[indices], y_test[indices],
        n=n_show, name="thermal_reconstruction_examples.png",
    )

    scores, _ = detector.predict_score(X_test)
    plot_roc_pr_curves(y_test, scores, name="thermal_roc_pr_curves.png")

    logger.info("=== Thermal model training complete ===")

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    train()
