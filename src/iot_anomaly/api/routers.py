"""HTTP routes.

Prediction endpoints are plain ``def`` functions on purpose: model inference is
CPU-bound, so FastAPI runs them in its thread pool instead of blocking the event loop.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status

from iot_anomaly import __version__
from iot_anomaly.api import services
from iot_anomaly.api.dependencies import (
    RegistryDep,
    RepositoryDep,
    SensorDetectorDep,
    SettingsDep,
    ThermalDetectorDep,
)
from iot_anomaly.api.schemas import (
    DeleteResponse,
    ErrorResponse,
    FusionPrediction,
    HealthResponse,
    MetricsResponse,
    PredictionRecordOut,
    SensorInput,
    SensorPrediction,
    ThermalPrediction,
)
from iot_anomaly.api.security import require_api_key
from iot_anomaly.evaluation import load_metrics
from iot_anomaly.fusion import validate_weights

general = APIRouter(tags=["General"])
predictions = APIRouter(tags=["Predictions"])

_MODEL_ERRORS: dict[int | str, dict[str, object]] = {
    503: {"model": ErrorResponse, "description": "Model not loaded"},
}
_UPLOAD_ERRORS: dict[int | str, dict[str, object]] = {
    **_MODEL_ERRORS,
    400: {"model": ErrorResponse, "description": "File is not a valid image"},
    413: {"model": ErrorResponse, "description": "File too large"},
    415: {"model": ErrorResponse, "description": "Unsupported media type"},
}


def _read_image_upload(file: UploadFile, max_bytes: int) -> bytes:
    """Read an uploaded image enforcing content type and size limits."""
    if not (file.content_type or "").startswith("image/"):
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "File must be an image")
    content = file.file.read(max_bytes + 1)
    if len(content) > max_bytes:
        raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, f"File exceeds {max_bytes} bytes")
    if not content:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Empty file")
    return content


# --------------------------------------------------------------------------- general


@general.get("/", summary="Service information")
def root() -> dict[str, str]:
    return {"app": "IoT Anomaly Detection API", "version": __version__, "docs": "/docs"}


@general.get("/health", response_model=HealthResponse, summary="Liveness and readiness")
def health(registry: RegistryDep, repository: RepositoryDep) -> HealthResponse:
    db_ok = repository.is_healthy()
    models_ok = registry.sensor is not None and registry.thermal is not None
    return HealthResponse(
        api_status="healthy" if db_ok and models_ok else "degraded",
        version=__version__,
        sensor_model_loaded=registry.sensor is not None,
        thermal_model_loaded=registry.thermal is not None,
        database_status="ok" if db_ok else "error",
    )


@general.get("/model-info", summary="Loaded models and their calibration")
def model_info(registry: RegistryDep, settings: SettingsDep) -> dict[str, object]:
    def calibration(detector: object | None) -> dict[str, float] | None:
        calibrator = getattr(detector, "calibrator", None)
        return asdict(calibrator) if calibrator is not None else None

    return {
        "sensor_model": {
            "type": "IsolationForest",
            "library": "scikit-learn",
            "loaded": registry.sensor is not None,
            "calibration": calibration(registry.sensor),
        },
        "thermal_model": {
            "type": "ConvAutoencoder",
            "library": "TensorFlow/Keras",
            "input_shape": [32, 32, 1],
            "loaded": registry.thermal is not None,
            "calibration": calibration(registry.thermal),
        },
        "fusion": {
            "type": "late fusion (weighted average of calibrated scores)",
            "default_sensor_weight": settings.fusion_sensor_weight,
            "default_thermal_weight": settings.fusion_thermal_weight,
            "default_threshold": settings.fusion_threshold,
        },
    }


@general.get("/metrics", response_model=MetricsResponse, summary="Offline evaluation metrics")
def metrics(settings: SettingsDep) -> MetricsResponse:
    return MetricsResponse(
        isolation_forest=load_metrics("isolation_forest", settings.metrics_dir),
        baseline_zscore=load_metrics("baseline_zscore", settings.metrics_dir),
        thermal_autoencoder=load_metrics("thermal_autoencoder", settings.metrics_dir),
        fusion_config={
            "sensor_weight": settings.fusion_sensor_weight,
            "thermal_weight": settings.fusion_thermal_weight,
            "threshold": settings.fusion_threshold,
        },
    )


# ----------------------------------------------------------------------- predictions


@predictions.post(
    "/predict/sensor",
    response_model=SensorPrediction,
    responses=_MODEL_ERRORS,
    summary="Score one sensor reading",
)
def predict_sensor(
    reading: SensorInput, detector: SensorDetectorDep, repository: RepositoryDep
) -> SensorPrediction:
    return services.predict_sensor(reading, detector, repository)


@predictions.post(
    "/predict/thermal",
    response_model=ThermalPrediction,
    responses=_UPLOAD_ERRORS,
    summary="Score one thermal image",
)
def predict_thermal(
    detector: ThermalDetectorDep,
    repository: RepositoryDep,
    settings: SettingsDep,
    file: Annotated[UploadFile, File(description="Grayscale thermal image (PNG/JPEG)")],
) -> ThermalPrediction:
    content = _read_image_upload(file, settings.max_upload_bytes)
    return services.predict_thermal(content, detector, repository)


@predictions.post(
    "/predict/fusion",
    response_model=FusionPrediction,
    responses=_UPLOAD_ERRORS,
    summary="Combine a sensor reading and a thermal image",
)
def predict_fusion(
    sensor_detector: SensorDetectorDep,
    thermal_detector: ThermalDetectorDep,
    repository: RepositoryDep,
    settings: SettingsDep,
    file: Annotated[UploadFile, File()],
    temperature: Annotated[float, Form(ge=0, le=200)],
    vibration: Annotated[float, Form(ge=0, le=50)],
    pressure: Annotated[float, Form(ge=0, le=200)],
    current: Annotated[float, Form(ge=0, le=50)],
    rpm: Annotated[float, Form(ge=0, le=5000)],
    sensor_weight: Annotated[float | None, Form(ge=0, le=1)] = None,
    thermal_weight: Annotated[float | None, Form(ge=0, le=1)] = None,
    global_threshold: Annotated[float | None, Form(ge=0, le=1)] = None,
) -> FusionPrediction:
    sw = settings.fusion_sensor_weight if sensor_weight is None else sensor_weight
    tw = settings.fusion_thermal_weight if thermal_weight is None else thermal_weight
    threshold = settings.fusion_threshold if global_threshold is None else global_threshold
    try:
        validate_weights(sw, tw)
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc

    reading = SensorInput(
        temperature=temperature, vibration=vibration, pressure=pressure, current=current, rpm=rpm
    )
    content = _read_image_upload(file, settings.max_upload_bytes)
    return services.predict_fusion(
        reading,
        content,
        sensor_detector,
        thermal_detector,
        repository,
        sensor_weight=sw,
        thermal_weight=tw,
        global_threshold=threshold,
    )


@predictions.get(
    "/predictions", response_model=list[PredictionRecordOut], summary="Prediction history"
)
def list_predictions(
    repository: RepositoryDep, limit: Annotated[int, Query(ge=1, le=1000)] = 100
) -> list[PredictionRecordOut]:
    return [PredictionRecordOut.model_validate(asdict(r)) for r in repository.list(limit)]


@predictions.delete(
    "/predictions",
    response_model=DeleteResponse,
    dependencies=[Depends(require_api_key)],
    responses={
        401: {"model": ErrorResponse, "description": "Invalid or missing API key"},
        403: {"model": ErrorResponse, "description": "Admin endpoints disabled"},
    },
    summary="Delete the whole history (requires X-API-Key)",
)
def delete_predictions(repository: RepositoryDep) -> DeleteResponse:
    deleted = repository.clear()
    return DeleteResponse(message="Prediction history deleted", deleted_count=deleted)
