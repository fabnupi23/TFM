"""Late fusion of the sensor and thermal anomaly scores."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

DEFAULT_SENSOR_WEIGHT = 0.5
DEFAULT_THERMAL_WEIGHT = 0.5
DEFAULT_GLOBAL_THRESHOLD = 0.5
_TOLERANCE = 1e-6


@dataclass(frozen=True)
class FusionResult:
    sensor_score: float
    thermal_score: float
    global_score: float
    is_anomaly: bool
    sensor_weight: float
    thermal_weight: float
    threshold: float
    dominant_modality: str
    explanation: str

    @property
    def classification(self) -> str:
        return "anomaly" if self.is_anomaly else "normal"

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "classification": self.classification}


def validate_weights(sensor_weight: float, thermal_weight: float) -> None:
    """Weights must lie in ``[0, 1]`` and sum to 1."""
    if not (0 <= sensor_weight <= 1 and 0 <= thermal_weight <= 1):
        raise ValueError("Weights must be between 0 and 1")
    if abs(sensor_weight + thermal_weight - 1.0) > _TOLERANCE:
        raise ValueError(f"Weights must sum to 1, got {sensor_weight} + {thermal_weight}")


def fuse_scores(
    sensor_score: float,
    thermal_score: float,
    sensor_weight: float = DEFAULT_SENSOR_WEIGHT,
    thermal_weight: float = DEFAULT_THERMAL_WEIGHT,
    global_threshold: float = DEFAULT_GLOBAL_THRESHOLD,
) -> FusionResult:
    """Weighted average of calibrated scores; anomaly if ``global_score >= threshold``.

    Because each modality is calibrated so that 0.5 is its own decision threshold,
    the default global threshold of 0.5 is directly interpretable.
    """
    validate_weights(sensor_weight, thermal_weight)
    for label, value in (("sensor_score", sensor_score), ("thermal_score", thermal_score)):
        if not 0 <= value <= 1:
            raise ValueError(f"{label} must be in [0, 1], got {value}")
    if not 0 <= global_threshold <= 1:
        raise ValueError("global_threshold must be in [0, 1]")

    weighted_sensor = sensor_weight * sensor_score
    weighted_thermal = thermal_weight * thermal_score
    global_score = weighted_sensor + weighted_thermal
    is_anomaly = global_score >= global_threshold

    dominant = "sensor" if weighted_sensor >= weighted_thermal else "thermal"
    contribution = max(weighted_sensor, weighted_thermal) / (global_score or 1.0)
    verdict = (
        f"Anomaly detected (global score {global_score:.3f} >= threshold {global_threshold})"
        if is_anomaly
        else f"Normal operation (global score {global_score:.3f} < threshold {global_threshold})"
    )
    explanation = (
        f"{verdict} | dominant modality: {dominant} ({contribution:.1%} of the score) | "
        f"sensor={sensor_score:.3f} (w={sensor_weight}), thermal={thermal_score:.3f} "
        f"(w={thermal_weight})"
    )
    return FusionResult(
        sensor_score=float(sensor_score),
        thermal_score=float(thermal_score),
        global_score=float(global_score),
        is_anomaly=bool(is_anomaly),
        sensor_weight=float(sensor_weight),
        thermal_weight=float(thermal_weight),
        threshold=float(global_threshold),
        dominant_modality=dominant,
        explanation=explanation,
    )
