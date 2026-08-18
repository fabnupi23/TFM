import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

PASS = 0
FAIL = 0

def check(label, condition):
    global PASS, FAIL
    if condition:
        logger.info(f"  [PASS] {label}")
        PASS += 1
    else:
        logger.error(f"  [FAIL] {label}")
        FAIL += 1

def main():
    global PASS, FAIL
    PASS = 0
    FAIL = 0
    logger.info("=== Smoke Test ===")

    from src.config import MODELS_DIR, METRICS_DIR, FIGURES_DIR, DATA_DIR, DB_PATH

    check("Models directory exists", MODELS_DIR.exists())
    check("Metrics directory exists", METRICS_DIR.exists())
    check("Figures directory exists", FIGURES_DIR.exists())

    check("Isolation Forest model exists",
          (MODELS_DIR / "sensor_model.joblib").exists())
    check("Baseline model exists",
          (MODELS_DIR / "baseline_model.joblib").exists())
    check("Thermal model exists",
          (MODELS_DIR / "thermal_model.keras").exists())
    check("Thermal threshold exists",
          (MODELS_DIR / "thermal_threshold.json").exists())

    check("Sensor data exists",
          (DATA_DIR / "raw" / "sensor_data.csv").exists())

    check("Isolation Forest metrics exist",
          (METRICS_DIR / "isolation_forest.json").exists())
    check("Baseline metrics exist",
          (METRICS_DIR / "baseline_zscore.json").exists())
    check("Thermal metrics exist",
          (METRICS_DIR / "thermal_autoencoder.json").exists())

    expected_figures = [
        "sensor_timeseries.png",
        "sensor_confusion_matrix.png",
        "baseline_confusion_matrix.png",
        "sensor_score_distribution.png",
        "sensor_anomalies_over_time.png",
        "sensor_comparison_variables.png",
        "sensor_histograms.png",
        "sensor_roc_pr_curves.png",
        "thermal_training_history.png",
        "thermal_error_distribution.png",
        "thermal_confusion_matrix.png",
        "thermal_reconstruction_examples.png",
        "thermal_roc_pr_curves.png",
        "architecture_diagram.png",
    ]
    for fig in expected_figures:
        check(f"Figure exists: {fig}", (FIGURES_DIR / fig).exists())

    check("Database exists", DB_PATH.exists())

    try:
        (MODELS_DIR / "sensor_model.joblib")
        import joblib
        data = joblib.load(MODELS_DIR / "sensor_model.joblib")
        check("Sensor model loads correctly",
              "model" in data and "threshold" in data)
    except Exception as e:
        check(f"Sensor model load failed: {e}", False)

    try:
        from src.sensor_model import SensorAnomalyDetector
        from src.sensor_data import SENSOR_COLUMNS
        check("Sensor columns defined", len(SENSOR_COLUMNS) == 5)
    except Exception as e:
        check(f"Sensor module import failed: {e}", False)

    try:
        from src.fusion import fusion_score
        result = fusion_score(0.1, 0.2)
        check("Fusion function works",
              abs(result["global_score"] - 0.15) < 0.01)
    except Exception as e:
        check(f"Fusion function failed: {e}", False)

    try:
        from src.database import init_db, save_prediction, get_predictions
        init_db()
        pid = save_prediction("test", "normal")
        preds = get_predictions()
        check("Database save/get works", len(preds) > 0)
    except Exception as e:
        check(f"Database operations failed: {e}", False)

    total = PASS + FAIL
    logger.info(f"\n=== Results: {PASS}/{total} passed, {FAIL}/{total} failed ===")
    return FAIL == 0

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
