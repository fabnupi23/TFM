import numpy as np
import io
import base64
import logging
from PIL import Image
from iot_anomaly.config import PROCESSED_DIR
from iot_anomaly.models.sensor import SensorAnomalyDetector
from iot_anomaly.models.thermal import ThermalAnomalyDetector
from iot_anomaly.fusion import fusion_score, DEFAULT_SENSOR_WEIGHT, DEFAULT_THERMAL_WEIGHT, DEFAULT_GLOBAL_THRESHOLD
from iot_anomaly.storage import save_prediction, get_predictions, delete_predictions

logger = logging.getLogger(__name__)

def predict_sensor(data: dict, detector: SensorAnomalyDetector):
    import joblib
    scaler_path = PROCESSED_DIR / "scaler.pkl"
    if not scaler_path.exists():
        raise FileNotFoundError("Scaler not found. Train models first.")
    scaler = joblib.load(scaler_path)
    features = np.array([[data["temperature"], data["vibration"],
                          data["pressure"], data["current"], data["rpm"]]])
    X_scaled = scaler.transform(features)
    score = detector.predict_score(X_scaled)[0]
    is_anomaly = bool(score > 0.5)
    classification = "anomaly" if is_anomaly else "normal"
    pid = save_prediction("sensor", classification, sensor_score=float(score))
    return {
        "prediction_type": "sensor",
        "sensor_score": float(score),
        "classification": classification,
        "is_anomaly": is_anomaly,
        "model": "IsolationForest",
        "created_at": None,
        "details": {"db_id": pid, "input": data},
    }

def predict_thermal(image_bytes: bytes, detector: ThermalAnomalyDetector):
    img = Image.open(io.BytesIO(image_bytes)).convert("L")
    img = img.resize((32, 32))
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = arr.reshape(1, 32, 32, 1)
    score, errors = detector.predict_score(arr)
    error_val = float(errors[0])
    score_val = float(score[0])
    is_anomaly = score_val > 0.5
    classification = "anomaly" if is_anomaly else "normal"
    reconstruction = detector.reconstruct(arr)

    orig_b64 = _img_to_b64(arr[0])
    recon_b64 = _img_to_b64(reconstruction[0])
    diff = np.abs(arr[0] - reconstruction[0])
    diff_b64 = _img_to_b64(diff)

    pid = save_prediction("thermal", classification, thermal_score=score_val)
    return {
        "prediction_type": "thermal",
        "thermal_score": score_val,
        "reconstruction_error": error_val,
        "threshold": detector.threshold,
        "classification": classification,
        "is_anomaly": is_anomaly,
        "model": "AutoencoderCNN",
        "created_at": None,
        "details": {
            "db_id": pid,
            "original_image_b64": orig_b64,
            "reconstruction_b64": recon_b64,
            "difference_b64": diff_b64,
        },
    }

def _img_to_b64(img_array):
    img_array = np.clip(img_array * 255, 0, 255).astype(np.uint8)
    if img_array.ndim == 3:
        img_array = img_array.squeeze()
    img = Image.fromarray(img_array, mode="L")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")

def predict_fusion(sensor_data: dict, image_bytes: bytes,
                   sensor_detector: SensorAnomalyDetector,
                   thermal_detector: ThermalAnomalyDetector,
                   sensor_weight=DEFAULT_SENSOR_WEIGHT,
                   thermal_weight=DEFAULT_THERMAL_WEIGHT,
                   global_threshold=DEFAULT_GLOBAL_THRESHOLD):
    sensor_result = predict_sensor(sensor_data, sensor_detector)
    thermal_result = predict_thermal(image_bytes, thermal_detector)
    fusion = fusion_score(
        sensor_result["sensor_score"],
        thermal_result["thermal_score"],
        sensor_weight=sensor_weight,
        thermal_weight=thermal_weight,
        global_threshold=global_threshold,
    )
    pid = save_prediction(
        "fusion", fusion["classification"],
        sensor_score=fusion["sensor_score"],
        thermal_score=fusion["thermal_score"],
        global_score=fusion["global_score"],
        details={"sensor_input": sensor_data, "fusion": fusion},
    )
    return {
        "prediction_type": "fusion",
        "sensor_score": fusion["sensor_score"],
        "thermal_score": fusion["thermal_score"],
        "global_score": fusion["global_score"],
        "classification": fusion["classification"],
        "is_anomaly": fusion["is_anomaly"],
        "sensor_weight": fusion["sensor_weight"],
        "thermal_weight": fusion["thermal_weight"],
        "threshold": fusion["threshold"],
        "explanation": fusion["explanation"],
        "sensor_details": sensor_result["details"],
        "thermal_details": thermal_result["details"],
        "created_at": None,
        "details": {"db_id": pid},
    }

def get_history(limit=100):
    return get_predictions(limit)

def clear_history():
    delete_predictions()
