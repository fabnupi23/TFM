"""Application settings.

All configurable values are read from environment variables prefixed with
``IOT_`` (or from a local ``.env`` file). See ``.env.example`` for the full list.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]

NORMAL_LABEL = 0
ANOMALY_LABEL = 1

THERMAL_SUBSETS = ("train_normal", "validation_normal", "test_normal", "test_anomaly")


class Settings(BaseSettings):
    """Runtime configuration, validated by pydantic."""

    model_config = SettingsConfigDict(
        env_prefix="IOT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Paths -------------------------------------------------------------
    data_dir: Path = PROJECT_ROOT / "data"
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"
    db_path: Path | None = Field(
        default=None, description="SQLite file. Defaults to <data_dir>/predictions.db"
    )

    # --- Reproducibility / modelling ----------------------------------------
    random_seed: int = 42
    threshold_percentile: float = Field(
        default=99.0,
        gt=50.0,
        lt=100.0,
        description="Percentile of the anomaly score on *normal validation data* used as "
        "decision threshold (99 -> target false-positive rate of ~1%).",
    )

    # --- Fusion defaults ----------------------------------------------------
    fusion_sensor_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    fusion_thermal_weight: float = Field(default=0.5, ge=0.0, le=1.0)
    fusion_threshold: float = Field(default=0.5, ge=0.0, le=1.0)

    # --- API ----------------------------------------------------------------
    api_key: SecretStr | None = Field(
        default=None,
        description="Required in the X-API-Key header for destructive endpoints. "
        "If unset, those endpoints are disabled.",
    )
    max_upload_bytes: int = Field(default=2 * 1024 * 1024, gt=0)
    api_url: str = "http://127.0.0.1:8000"
    log_level: str = "INFO"

    @field_validator("api_key", mode="before")
    @classmethod
    def _blank_api_key_means_disabled(cls, value: object) -> object:
        """``IOT_API_KEY=`` (blank) must disable admin endpoints, not accept an empty key."""
        if value is None:
            return None
        raw = value.get_secret_value() if isinstance(value, SecretStr) else str(value)
        if not raw.strip():
            return None
        if len(raw) < 12:
            raise ValueError("IOT_API_KEY must be at least 12 characters long")
        return value

    # --- Derived paths ------------------------------------------------------
    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def thermal_dir(self) -> Path:
        return self.data_dir / "thermal"

    @property
    def models_dir(self) -> Path:
        return self.artifacts_dir / "models"

    @property
    def metrics_dir(self) -> Path:
        return self.artifacts_dir / "metrics"

    @property
    def figures_dir(self) -> Path:
        return self.artifacts_dir / "figures"

    @property
    def logs_dir(self) -> Path:
        return self.artifacts_dir / "logs"

    @property
    def report_dir(self) -> Path:
        return self.artifacts_dir / "report"

    @property
    def database_path(self) -> Path:
        return self.db_path or self.data_dir / "predictions.db"

    @property
    def sensor_model_path(self) -> Path:
        return self.models_dir / "sensor_model.joblib"

    @property
    def baseline_model_path(self) -> Path:
        return self.models_dir / "baseline_model.joblib"

    @property
    def thermal_model_path(self) -> Path:
        return self.models_dir / "thermal_model.keras"

    @property
    def thermal_calibration_path(self) -> Path:
        return self.models_dir / "thermal_calibration.json"

    def ensure_dirs(self) -> None:
        """Create every directory the application writes to."""
        directories = [
            self.raw_dir,
            *(self.thermal_dir / subset for subset in THERMAL_SUBSETS),
            self.models_dir,
            self.metrics_dir,
            self.figures_dir,
            self.logs_dir,
            self.database_path.parent,
        ]
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings instance (cached)."""
    return Settings()
