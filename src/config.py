from pathlib import Path
import os

RANDOM_SEED = 42
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SAMPLES_DIR = DATA_DIR / "samples"
THERMAL_DIR = DATA_DIR / "thermal"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
METRICS_DIR = ARTIFACTS_DIR / "metrics"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
LOGS_DIR = ARTIFACTS_DIR / "logs"
REPORT_DIR = ARTIFACTS_DIR / "report"
DB_PATH = DATA_DIR / "predictions.db"

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")
API_HOST = "127.0.0.1"
API_PORT = 8000

NORMAL_LABEL = 0
ANOMALY_LABEL = 1

def ensure_dirs():
    for d in [RAW_DIR, PROCESSED_DIR, SAMPLES_DIR,
              THERMAL_DIR / "train_normal", THERMAL_DIR / "validation_normal",
              THERMAL_DIR / "test_normal", THERMAL_DIR / "test_anomaly",
              MODELS_DIR, METRICS_DIR, FIGURES_DIR, LOGS_DIR, REPORT_DIR]:
        d.mkdir(parents=True, exist_ok=True)
