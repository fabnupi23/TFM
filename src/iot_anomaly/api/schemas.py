"""Request/response models of the REST API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Classification = Literal["normal", "anomaly"]


class SensorInput(BaseModel):
    """One telemetry reading. Ranges reject physically implausible values."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "temperature": 70.5,
                    "vibration": 1.2,
                    "pressure": 100.2,
                    "current": 5.1,
                    "rpm": 1420,
                }
            ]
        }
    )

    temperature: float = Field(..., ge=0, le=200, description="Temperature (°C)")
    vibration: float = Field(..., ge=0, le=50, description="Vibration (mm/s)")
    pressure: float = Field(..., ge=0, le=200, description="Pressure (kPa)")
    current: float = Field(..., ge=0, le=50, description="Current (A)")
    rpm: float = Field(..., ge=0, le=5000, description="Rotational speed (RPM)")


class _PredictionBase(BaseModel):
    prediction_id: int
    created_at: str
    classification: Classification
    is_anomaly: bool
    decision_threshold: float = Field(
        0.5, description="Calibrated scores above this value are classified as anomalies"
    )


class SensorPrediction(_PredictionBase):
    prediction_type: Literal["sensor"] = "sensor"
    model: str = "IsolationForest"
    sensor_score: float = Field(..., ge=0, le=1)
    input: SensorInput


class ThermalImages(BaseModel):
    original_b64: str
    reconstruction_b64: str
    difference_b64: str


class ThermalPrediction(_PredictionBase):
    prediction_type: Literal["thermal"] = "thermal"
    model: str = "ConvAutoencoder"
    thermal_score: float = Field(..., ge=0, le=1)
    reconstruction_error: float
    reconstruction_error_threshold: float
    images: ThermalImages


class FusionPrediction(_PredictionBase):
    prediction_type: Literal["fusion"] = "fusion"
    sensor_score: float
    thermal_score: float
    global_score: float
    sensor_weight: float
    thermal_weight: float
    dominant_modality: Literal["sensor", "thermal"]
    explanation: str
    thermal_images: ThermalImages


class PredictionRecordOut(BaseModel):
    id: int
    created_at: str
    prediction_type: Literal["sensor", "thermal", "fusion"]
    classification: Classification
    sensor_score: float | None = None
    thermal_score: float | None = None
    global_score: float | None = None
    details: dict[str, Any] = {}


class HealthResponse(BaseModel):
    api_status: Literal["healthy", "degraded"]
    version: str
    sensor_model_loaded: bool
    thermal_model_loaded: bool
    database_status: Literal["ok", "error"]


class MetricsResponse(BaseModel):
    isolation_forest: dict[str, Any] | None = None
    baseline_zscore: dict[str, Any] | None = None
    thermal_autoencoder: dict[str, Any] | None = None
    fusion_config: dict[str, float]


class DeleteResponse(BaseModel):
    message: str
    deleted_count: int


class ErrorResponse(BaseModel):
    detail: str
