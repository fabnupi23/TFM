from pydantic import BaseModel, Field
from typing import Optional, Any

class SensorInput(BaseModel):
    temperature: float = Field(..., ge=0, le=200, description="Temperatura en °C")
    vibration: float = Field(..., ge=0, le=50, description="Vibración en mm/s")
    pressure: float = Field(..., ge=0, le=200, description="Presión en kPa")
    current: float = Field(..., ge=0, le=50, description="Corriente en A")
    rpm: float = Field(..., ge=0, le=5000, description="RPM")

class PredictionResponse(BaseModel):
    prediction_type: str
    sensor_score: Optional[float] = None
    thermal_score: Optional[float] = None
    global_score: Optional[float] = None
    classification: str
    is_anomaly: bool
    model: Optional[str] = None
    created_at: str
    details: dict[str, Any] = {}

class HealthResponse(BaseModel):
    api_status: str
    sensor_model_loaded: bool
    thermal_model_loaded: bool
    database_status: str

class MetricsResponse(BaseModel):
    isolation_forest: Optional[dict] = None
    baseline_zscore: Optional[dict] = None
    thermal_autoencoder: Optional[dict] = None
    fusion_config: dict = {}

class PredictionHistoryItem(BaseModel):
    id: int
    created_at: str
    prediction_type: str
    sensor_score: Optional[float] = None
    thermal_score: Optional[float] = None
    global_score: Optional[float] = None
    classification: str

class DeleteResponse(BaseModel):
    message: str
    deleted_count: int

class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None
