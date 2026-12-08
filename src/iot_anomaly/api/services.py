"""Prediction use-cases. Framework-agnostic: no FastAPI imports here."""

from __future__ import annotations

import numpy as np

from iot_anomaly.api.schemas import (
    FusionPrediction,
    SensorInput,
    SensorPrediction,
    ThermalImages,
    ThermalPrediction,
)
from iot_anomaly.data.sensor import SENSOR_COLUMNS
from iot_anomaly.data.thermal import array_to_png_base64, image_bytes_to_array
from iot_anomaly.fusion import fuse_scores
from iot_anomaly.models.sensor import SensorAnomalyDetector
from iot_anomaly.models.thermal import ThermalAnomalyDetector
from iot_anomaly.storage import PredictionRepository


def _classification(is_anomaly: bool) -> str:
    return "anomaly" if is_anomaly else "normal"


def score_sensor(reading: SensorInput, detector: SensorAnomalyDetector) -> float:
    features = np.array([[getattr(reading, c) for c in SENSOR_COLUMNS]], dtype=np.float64)
    return float(detector.predict_score(features)[0])


def score_thermal(
    image_bytes: bytes, detector: ThermalAnomalyDetector
) -> tuple[float, float, ThermalImages]:
    """Return ``(calibrated score, reconstruction MSE, images)`` for one image."""
    image = image_bytes_to_array(image_bytes)
    errors, reconstruction = detector.reconstruction_error(image)
    score = float(detector.predict_score(image)[0])
    images = ThermalImages(
        original_b64=array_to_png_base64(image[0]),
        reconstruction_b64=array_to_png_base64(reconstruction[0]),
        difference_b64=array_to_png_base64(np.abs(image[0] - reconstruction[0])),
    )
    return score, float(errors[0]), images


def predict_sensor(
    reading: SensorInput, detector: SensorAnomalyDetector, repository: PredictionRepository
) -> SensorPrediction:
    score = score_sensor(reading, detector)
    is_anomaly = score > 0.5
    record = repository.add(
        "sensor",
        _classification(is_anomaly),
        sensor_score=score,
        details={"input": reading.model_dump()},
    )
    return SensorPrediction(
        prediction_id=record.id,
        created_at=record.created_at,
        classification=record.classification,
        is_anomaly=is_anomaly,
        sensor_score=score,
        input=reading,
    )


def predict_thermal(
    image_bytes: bytes, detector: ThermalAnomalyDetector, repository: PredictionRepository
) -> ThermalPrediction:
    score, error, images = score_thermal(image_bytes, detector)
    is_anomaly = score > 0.5
    record = repository.add(
        "thermal",
        _classification(is_anomaly),
        thermal_score=score,
        details={"reconstruction_error": error},
    )
    return ThermalPrediction(
        prediction_id=record.id,
        created_at=record.created_at,
        classification=record.classification,
        is_anomaly=is_anomaly,
        thermal_score=score,
        reconstruction_error=error,
        reconstruction_error_threshold=detector.threshold,
        images=images,
    )


def predict_fusion(
    reading: SensorInput,
    image_bytes: bytes,
    sensor_detector: SensorAnomalyDetector,
    thermal_detector: ThermalAnomalyDetector,
    repository: PredictionRepository,
    sensor_weight: float,
    thermal_weight: float,
    global_threshold: float,
) -> FusionPrediction:
    """Score both modalities and combine them; stores a single 'fusion' record."""
    sensor_score = score_sensor(reading, sensor_detector)
    thermal_score, _, images = score_thermal(image_bytes, thermal_detector)
    result = fuse_scores(
        sensor_score,
        thermal_score,
        sensor_weight=sensor_weight,
        thermal_weight=thermal_weight,
        global_threshold=global_threshold,
    )
    record = repository.add(
        "fusion",
        result.classification,
        sensor_score=result.sensor_score,
        thermal_score=result.thermal_score,
        global_score=result.global_score,
        details={"input": reading.model_dump(), "explanation": result.explanation},
    )
    return FusionPrediction(
        prediction_id=record.id,
        created_at=record.created_at,
        classification=record.classification,
        is_anomaly=result.is_anomaly,
        decision_threshold=result.threshold,
        sensor_score=result.sensor_score,
        thermal_score=result.thermal_score,
        global_score=result.global_score,
        sensor_weight=result.sensor_weight,
        thermal_weight=result.thermal_weight,
        dominant_modality=result.dominant_modality,
        explanation=result.explanation,
        thermal_images=images,
    )
