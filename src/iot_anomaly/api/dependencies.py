"""Dependency-injection providers (models, repository, settings)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, HTTPException, Request, status

from iot_anomaly.config import Settings
from iot_anomaly.exceptions import ModelNotFoundError
from iot_anomaly.models.sensor import SensorAnomalyDetector
from iot_anomaly.models.thermal import ThermalAnomalyDetector
from iot_anomaly.storage import PredictionRepository

logger = logging.getLogger(__name__)


@dataclass
class ModelRegistry:
    """Models loaded at start-up; ``None`` means the artifact is not available."""

    sensor: SensorAnomalyDetector | None = None
    thermal: ThermalAnomalyDetector | None = None


def load_models(settings: Settings) -> ModelRegistry:
    """Load every available model; missing or broken artifacts are logged, not fatal."""
    registry = ModelRegistry()
    try:
        registry.sensor = SensorAnomalyDetector().load(settings.sensor_model_path)
    except ModelNotFoundError as exc:
        logger.warning("Sensor model unavailable: %s", exc)
    except Exception:
        logger.exception("Failed to load the sensor model")

    try:
        registry.thermal = ThermalAnomalyDetector().load(
            settings.thermal_model_path, settings.thermal_calibration_path
        )
    except ModelNotFoundError as exc:
        logger.warning("Thermal model unavailable: %s", exc)
    except Exception:
        logger.exception("Failed to load the thermal model")
    return registry


def get_settings_dep(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def get_registry(request: Request) -> ModelRegistry:
    registry: ModelRegistry = request.app.state.registry
    return registry


def get_repository(request: Request) -> PredictionRepository:
    repository: PredictionRepository = request.app.state.repository
    return repository


def get_sensor_detector(
    registry: Annotated[ModelRegistry, Depends(get_registry)],
) -> SensorAnomalyDetector:
    if registry.sensor is None:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "Sensor model not loaded. Train the models first."
        )
    return registry.sensor


def get_thermal_detector(
    registry: Annotated[ModelRegistry, Depends(get_registry)],
) -> ThermalAnomalyDetector:
    if registry.thermal is None:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "Thermal model not loaded. Train the models first."
        )
    return registry.thermal


SettingsDep = Annotated[Settings, Depends(get_settings_dep)]
RegistryDep = Annotated[ModelRegistry, Depends(get_registry)]
RepositoryDep = Annotated[PredictionRepository, Depends(get_repository)]
SensorDetectorDep = Annotated[SensorAnomalyDetector, Depends(get_sensor_detector)]
ThermalDetectorDep = Annotated[ThermalAnomalyDetector, Depends(get_thermal_detector)]
