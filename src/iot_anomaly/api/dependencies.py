from pathlib import Path
from iot_anomaly.config import MODELS_DIR, ensure_dirs
from iot_anomaly.models.sensor import SensorAnomalyDetector
from iot_anomaly.models.thermal import ThermalAnomalyDetector
from iot_anomaly.storage import init_db
import logging

logger = logging.getLogger(__name__)

sensor_detector = SensorAnomalyDetector()
thermal_detector = ThermalAnomalyDetector()

def load_models():
    ensure_dirs()
    init_db()
    sensor_ok = False
    thermal_ok = False
    sensor_path = MODELS_DIR / "sensor_model.joblib"
    thermal_path = MODELS_DIR / "thermal_model.keras"
    if sensor_path.exists():
        try:
            sensor_detector.load(sensor_path)
            sensor_ok = True
            logger.info("Sensor model loaded")
        except Exception as e:
            logger.error(f"Failed to load sensor model: {e}")
    else:
        logger.warning(f"Sensor model not found at {sensor_path}")
    if thermal_path.exists():
        try:
            thermal_detector.load(thermal_path)
            thermal_ok = True
            logger.info("Thermal model loaded")
        except Exception as e:
            logger.error(f"Failed to load thermal model: {e}")
    else:
        logger.warning(f"Thermal model not found at {thermal_path}")
    return sensor_ok, thermal_ok
