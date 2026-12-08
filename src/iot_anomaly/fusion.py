import logging

logger = logging.getLogger(__name__)

DEFAULT_SENSOR_WEIGHT = 0.5
DEFAULT_THERMAL_WEIGHT = 0.5
DEFAULT_GLOBAL_THRESHOLD = 0.5

def validate_weights(sensor_weight, thermal_weight):
    if not (0 <= sensor_weight <= 1) or not (0 <= thermal_weight <= 1):
        raise ValueError("Weights must be between 0 and 1")
    if abs(sensor_weight + thermal_weight - 1.0) > 1e-6:
        raise ValueError(f"Weights must sum to 1, got {sensor_weight} + {thermal_weight}")

def fusion_score(sensor_score, thermal_score,
                 sensor_weight=DEFAULT_SENSOR_WEIGHT,
                 thermal_weight=DEFAULT_THERMAL_WEIGHT,
                 global_threshold=DEFAULT_GLOBAL_THRESHOLD):
    validate_weights(sensor_weight, thermal_weight)
    global_score = sensor_weight * sensor_score + thermal_weight * thermal_score
    is_anomaly = global_score >= global_threshold
    explanation = _generate_explanation(sensor_score, thermal_score, sensor_weight,
                                        thermal_weight, global_score, is_anomaly,
                                        global_threshold)
    return {
        "sensor_score": float(sensor_score),
        "thermal_score": float(thermal_score),
        "global_score": float(global_score),
        "classification": "anomaly" if is_anomaly else "normal",
        "is_anomaly": bool(is_anomaly),
        "sensor_weight": float(sensor_weight),
        "thermal_weight": float(thermal_weight),
        "threshold": float(global_threshold),
        "explanation": explanation,
    }

def _generate_explanation(sensor_score, thermal_score, sensor_weight,
                          thermal_weight, global_score, is_anomaly,
                          global_threshold=0.5):
    weighted_sensor = sensor_weight * sensor_score
    weighted_thermal = thermal_weight * thermal_score
    if weighted_sensor > weighted_thermal:
        dominant = "sensores"
        contribution = weighted_sensor / (weighted_sensor + weighted_thermal + 1e-10)
    else:
        dominant = "térmica"
        contribution = weighted_thermal / (weighted_sensor + weighted_thermal + 1e-10)

    parts = []
    if is_anomaly:
        parts.append(f"Se detectó anomalía (score global {global_score:.3f} ≥ umbral {global_threshold})")
    else:
        parts.append(f"Operación normal (score global {global_score:.3f} < umbral {global_threshold})")
    parts.append(f"La modalidad dominante es {dominant} con contribución del {contribution:.1%}")
    parts.append(f"Sensor score: {sensor_score:.3f} (peso {sensor_weight}), Térmico score: {thermal_score:.3f} (peso {thermal_weight})")
    return " | ".join(parts)
