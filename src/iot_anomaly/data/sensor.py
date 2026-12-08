import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from iot_anomaly.config import RANDOM_SEED, RAW_DIR, PROCESSED_DIR, ensure_dirs
import logging

logger = logging.getLogger(__name__)

SENSOR_COLUMNS = ["temperature", "vibration", "pressure", "current", "rpm"]
TARGET_COLUMN = "label"

def generate_sensor_data(n_samples=5500, anomaly_ratio=0.05, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)
    n_normal = int(n_samples * (1 - anomaly_ratio))
    n_anomaly = n_samples - n_normal

    t = np.arange(n_normal, dtype=np.float64)
    temp = 70.0 + 5.0 * np.sin(2 * np.pi * t / 500) + rng.normal(0, 0.8, n_normal)
    rpm_base = 1400 + 100 * np.sin(2 * np.pi * t / 800) + rng.normal(0, 20, n_normal)
    vibration = 1.0 + 0.4 * np.sin(2 * np.pi * t / 300) + 0.002 * (temp - 70) + rng.normal(0, 0.2, n_normal)
    pressure = 100.0 + 1.5 * np.sin(2 * np.pi * t / 600) + rng.normal(0, 0.3, n_normal)
    current = 5.0 + 0.003 * (rpm_base - 1400) + 0.02 * (temp - 70) + rng.normal(0, 0.3, n_normal)
    rpm = rpm_base

    normal_df = pd.DataFrame({
        "temperature": temp, "vibration": vibration, "pressure": pressure,
        "current": current, "rpm": rpm, "label": 0
    })

    anomaly_types = [
        {"temperature": 15.0, "vibration": 0.0, "pressure": 0.0, "current": 0.0, "rpm": 0.0},
        {"temperature": 0.0, "vibration": 2.5, "pressure": 0.0, "current": 0.0, "rpm": 0.0},
        {"temperature": 0.0, "vibration": 0.0, "pressure": -8.0, "current": 0.0, "rpm": 0.0},
        {"temperature": 0.0, "vibration": 0.0, "pressure": 0.0, "current": 4.0, "rpm": 0.0},
        {"temperature": 0.0, "vibration": 0.0, "pressure": 0.0, "current": 0.0, "rpm": 300},
        {"temperature": 10.0, "vibration": 1.5, "pressure": -3.0, "current": 2.0, "rpm": 150},
    ]

    anomalies = []
    remaining = n_anomaly
    while remaining > 0:
        for at in anomaly_types:
            if remaining <= 0:
                break
            row = {
                "temperature": 75.0 + rng.normal(0, 1.5),
                "vibration": 1.5 + rng.normal(0, 0.3),
                "pressure": 100.0 + rng.normal(0, 0.5),
                "current": 5.5 + rng.normal(0, 0.4),
                "rpm": 1450 + rng.normal(0, 30),
            }
            for k, v in at.items():
                if v != 0:
                    row[k] += v + rng.normal(0, 0.3)
            row["label"] = 1
            anomalies.append(row)
            remaining -= 1

    anomaly_df = pd.DataFrame(anomalies)
    df = pd.concat([normal_df, anomaly_df], ignore_index=True)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    return df

def validate_sensor_data(df):
    required = SENSOR_COLUMNS + [TARGET_COLUMN]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    for col in SENSOR_COLUMNS:
        if not np.issubdtype(df[col].dtype, np.number):
            raise ValueError(f"Column {col} is not numeric")
    return True

def preprocess_sensor_data(df, scaler=None, fit_scaler=True):
    validate_sensor_data(df)
    X = df[SENSOR_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()
    if df.isnull().sum().sum() > 0:
        X = X.fillna(X.median())
        logger.warning("Missing values filled with median")
    if fit_scaler:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        if scaler is None:
            raise ValueError("scaler required when fit_scaler=False")
        X_scaled = scaler.transform(X)
    return X_scaled, y, scaler

def split_sensor_data(df, train_ratio=0.6, val_ratio=0.2, seed=RANDOM_SEED):
    train_df, temp_df = train_test_split(df, test_size=(1 - train_ratio), random_state=seed, shuffle=False)
    val_ratio_adjusted = val_ratio / (1 - train_ratio)
    val_df, test_df = train_test_split(temp_df, test_size=(1 - val_ratio_adjusted), random_state=seed, shuffle=False)
    return train_df, val_df, test_df

def save_sensor_data(df, filename="sensor_data.csv"):
    ensure_dirs()
    path = RAW_DIR / filename
    df.to_csv(path, index=False)
    logger.info(f"Saved sensor data to {path}")

def load_sensor_data(filename="sensor_data.csv"):
    path = RAW_DIR / filename
    return pd.read_csv(path)

def save_processed_data(X_train, X_val, X_test, y_train, y_val, y_test, scaler):
    ensure_dirs()
    np.save(PROCESSED_DIR / "X_train.npy", X_train)
    np.save(PROCESSED_DIR / "X_val.npy", X_val)
    np.save(PROCESSED_DIR / "X_test.npy", X_test)
    np.save(PROCESSED_DIR / "y_train.npy", y_train)
    np.save(PROCESSED_DIR / "y_val.npy", y_val)
    np.save(PROCESSED_DIR / "y_test.npy", y_test)
    import joblib
    joblib.dump(scaler, PROCESSED_DIR / "scaler.pkl")
    logger.info("Saved processed data")

def load_processed_data():
    import joblib
    return (
        np.load(PROCESSED_DIR / "X_train.npy"),
        np.load(PROCESSED_DIR / "X_val.npy"),
        np.load(PROCESSED_DIR / "X_test.npy"),
        np.load(PROCESSED_DIR / "y_train.npy"),
        np.load(PROCESSED_DIR / "y_val.npy"),
        np.load(PROCESSED_DIR / "y_test.npy"),
        joblib.load(PROCESSED_DIR / "scaler.pkl"),
    )
