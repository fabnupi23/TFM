"""Synthetic sensor telemetry: generation, validation and splitting."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from iot_anomaly.exceptions import DataValidationError

logger = logging.getLogger(__name__)

SENSOR_COLUMNS: list[str] = ["temperature", "vibration", "pressure", "current", "rpm"]
TARGET_COLUMN = "label"

# Additive offsets that define each synthetic failure mode.
_ANOMALY_TYPES: list[dict[str, float]] = [
    {"temperature": 15.0},  # overheating
    {"vibration": 2.5},  # mechanical looseness / imbalance
    {"pressure": -8.0},  # leak
    {"current": 4.0},  # electrical overload
    {"rpm": 300.0},  # overspeed
    {"temperature": 10.0, "vibration": 1.5, "pressure": -3.0, "current": 2.0, "rpm": 150.0},
]


def generate_sensor_data(
    n_samples: int = 5500, anomaly_ratio: float = 0.05, seed: int = 42
) -> pd.DataFrame:
    """Generate a labelled, shuffled telemetry dataset.

    Normal operation follows correlated periodic signals with Gaussian noise;
    anomalies are drawn from six failure modes (see ``_ANOMALY_TYPES``).
    """
    if not 0.0 <= anomaly_ratio < 1.0:
        raise ValueError("anomaly_ratio must be in [0, 1)")
    rng = np.random.default_rng(seed)
    n_normal = int(n_samples * (1 - anomaly_ratio))
    n_anomaly = n_samples - n_normal

    t = np.arange(n_normal, dtype=np.float64)
    temp = 70.0 + 5.0 * np.sin(2 * np.pi * t / 500) + rng.normal(0, 0.8, n_normal)
    rpm = 1400 + 100 * np.sin(2 * np.pi * t / 800) + rng.normal(0, 20, n_normal)
    vibration = (
        1.0 + 0.4 * np.sin(2 * np.pi * t / 300) + 0.002 * (temp - 70) + rng.normal(0, 0.2, n_normal)
    )
    pressure = 100.0 + 1.5 * np.sin(2 * np.pi * t / 600) + rng.normal(0, 0.3, n_normal)
    current = 5.0 + 0.003 * (rpm - 1400) + 0.02 * (temp - 70) + rng.normal(0, 0.3, n_normal)

    normal_df = pd.DataFrame(
        {
            "temperature": temp,
            "vibration": vibration,
            "pressure": pressure,
            "current": current,
            "rpm": rpm,
            TARGET_COLUMN: 0,
        }
    )

    anomalies: list[dict[str, float]] = []
    for i in range(n_anomaly):
        offsets = _ANOMALY_TYPES[i % len(_ANOMALY_TYPES)]
        row = {
            "temperature": 75.0 + rng.normal(0, 1.5),
            "vibration": 1.5 + rng.normal(0, 0.3),
            "pressure": 100.0 + rng.normal(0, 0.5),
            "current": 5.5 + rng.normal(0, 0.4),
            "rpm": 1450 + rng.normal(0, 30),
        }
        for column, offset in offsets.items():
            row[column] += offset + rng.normal(0, 0.3)
        row[TARGET_COLUMN] = 1
        anomalies.append(row)

    df = pd.concat([normal_df, pd.DataFrame(anomalies)], ignore_index=True)
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


def validate_sensor_data(df: pd.DataFrame, require_label: bool = True) -> None:
    """Raise :class:`DataValidationError` if ``df`` does not match the schema."""
    required = SENSOR_COLUMNS + ([TARGET_COLUMN] if require_label else [])
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise DataValidationError(f"Missing columns: {missing}")
    non_numeric = [c for c in SENSOR_COLUMNS if not pd.api.types.is_numeric_dtype(df[c])]
    if non_numeric:
        raise DataValidationError(f"Non-numeric columns: {non_numeric}")


def features_and_labels(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(X, y)`` as float/int arrays. Missing values are median-imputed."""
    validate_sensor_data(df)
    features = df[SENSOR_COLUMNS]
    if features.isna().any().any():
        logger.warning("Missing sensor values imputed with the column median")
        features = features.fillna(features.median())
    return features.to_numpy(dtype=np.float64), df[TARGET_COLUMN].to_numpy(dtype=np.int64)


def split_sensor_data(
    df: pd.DataFrame, train_ratio: float = 0.6, val_ratio: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Sequential train/validation/test split (the dataset is already shuffled)."""
    if train_ratio <= 0 or val_ratio <= 0 or train_ratio + val_ratio >= 1:
        raise ValueError("Ratios must be positive and sum to less than 1")
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)
    return df.iloc[:train_end], df.iloc[train_end:val_end], df.iloc[val_end:]


def save_sensor_data(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    logger.info("Saved sensor data to %s", path)


def load_sensor_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    validate_sensor_data(df)
    return df
