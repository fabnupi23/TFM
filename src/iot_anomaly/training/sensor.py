import logging
import numpy as np
from iot_anomaly.config import ensure_dirs
from iot_anomaly.data.sensor import (generate_sensor_data, split_sensor_data,
                              preprocess_sensor_data, save_processed_data,
                              load_processed_data)
from iot_anomaly.models.sensor import SensorAnomalyDetector, BaselineZScore
from iot_anomaly.evaluation import save_metrics
from iot_anomaly.visualization import (plot_sensor_timeseries, plot_confusion_matrix,
                                plot_score_distribution, plot_anomalies_over_time,
                                plot_comparison_variables, plot_roc_pr_curves,
                                plot_sensor_comparison_histogram)

logger = logging.getLogger(__name__)

def train():
    ensure_dirs()
    logger.info("=== Starting sensor model training ===")

    df = generate_sensor_data()
    save_sensor_data_path = __import__("iot_anomaly.data.sensor", fromlist=["save_sensor_data"])
    from iot_anomaly.data.sensor import save_sensor_data
    save_sensor_data(df)

    plot_sensor_timeseries(df)

    train_df, val_df, test_df = split_sensor_data(df)
    logger.info(f"Split: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")

    X_train, y_train, scaler = preprocess_sensor_data(train_df)
    X_val, y_val, _ = preprocess_sensor_data(val_df, scaler=scaler, fit_scaler=False)
    X_test, y_test, _ = preprocess_sensor_data(test_df, scaler=scaler, fit_scaler=False)

    save_processed_data(X_train, X_val, X_test, y_train, y_val, y_test, scaler)

    normal_idx = np.where(y_train == 0)[0]
    X_train_normal = X_train[normal_idx]
    logger.info(f"Training with {len(X_train_normal)} normal samples")

    iso = SensorAnomalyDetector()
    iso.fit(X_train_normal)
    iso.save()

    iso_metrics = iso.evaluate(X_test, y_test)
    save_metrics("isolation_forest", iso_metrics)
    logger.info(f"Isolation Forest metrics: {iso_metrics}")

    baseline = BaselineZScore()
    baseline.fit(X_train_normal)
    baseline.save()

    baseline_metrics = baseline.evaluate(X_test, y_test)
    save_metrics("baseline_zscore", baseline_metrics)
    logger.info(f"Baseline metrics: {baseline_metrics}")

    _, iso_scores = iso.predict(X_test)
    _, baseline_scores = baseline.predict(X_test)

    plot_confusion_matrix(
        np.array(iso_metrics["confusion_matrix"]),
        ["Normal", "Anomalía"],
        name="sensor_confusion_matrix.png",
        title="Isolation Forest - Matriz de confusión",
    )
    plot_confusion_matrix(
        np.array(baseline_metrics["confusion_matrix"]),
        ["Normal", "Anomalía"],
        name="baseline_confusion_matrix.png",
        title="Baseline Z-Score - Matriz de confusión",
    )

    normal_scores = iso_scores[y_test == 0]
    anomaly_scores = iso_scores[y_test == 1]
    plot_score_distribution(normal_scores, anomaly_scores,
                            name="sensor_score_distribution.png")

    plot_anomalies_over_time(y_test, iso_scores, name="sensor_anomalies_over_time.png")

    plot_comparison_variables(X_test, y_test, scaler, name="sensor_comparison_variables.png")
    plot_sensor_comparison_histogram(X_test, y_test, scaler, name="sensor_histograms.png")

    plot_roc_pr_curves(y_test, iso_scores, name="sensor_roc_pr_curves.png")

    comparison = {
        "model": "IsolationForest",
        "baseline": "Z-Score",
        "isolation_forest": iso_metrics,
        "baseline_zscore": baseline_metrics,
    }
    save_metrics("comparison", comparison)
    logger.info("=== Sensor model training complete ===")

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    train()
