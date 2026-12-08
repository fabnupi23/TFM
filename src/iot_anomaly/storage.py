import sqlite3
import json
import logging
from datetime import datetime
from iot_anomaly.config import DB_PATH, ensure_dirs

logger = logging.getLogger(__name__)

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    prediction_type TEXT NOT NULL,
    sensor_score REAL,
    thermal_score REAL,
    global_score REAL,
    classification TEXT NOT NULL,
    details TEXT
)
"""

def init_db():
    ensure_dirs()
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute(CREATE_TABLE_SQL)
    conn.commit()
    conn.close()
    logger.info(f"Initialized database at {DB_PATH}")

def save_prediction(prediction_type, classification, sensor_score=None,
                    thermal_score=None, global_score=None, details=None):
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute(
        "INSERT INTO predictions (created_at, prediction_type, sensor_score, thermal_score, global_score, classification, details) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (datetime.utcnow().isoformat(), prediction_type, sensor_score, thermal_score,
         global_score, classification, json.dumps(details) if details else None),
    )
    conn.commit()
    last_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
    conn.close()
    return last_id

def get_predictions(limit=100):
    conn = sqlite3.connect(str(DB_PATH))
    rows = conn.execute(
        "SELECT id, created_at, prediction_type, sensor_score, thermal_score, global_score, classification, details FROM predictions ORDER BY id DESC LIMIT ?",
        (limit,),
    ).fetchall()
    conn.close()
    return [
        {
            "id": r[0],
            "created_at": r[1],
            "prediction_type": r[2],
            "sensor_score": r[3],
            "thermal_score": r[4],
            "global_score": r[5],
            "classification": r[6],
            "details": json.loads(r[7]) if r[7] else {},
        }
        for r in rows
    ]

def delete_predictions():
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("DELETE FROM predictions")
    conn.commit()
    conn.close()
    logger.info("Deleted all predictions")

def get_database_status():
    conn = sqlite3.connect(str(DB_PATH))
    try:
        count = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        return {"database_path": str(DB_PATH), "prediction_count": count, "status": "ok"}
    except Exception as e:
        return {"database_path": str(DB_PATH), "prediction_count": 0, "status": str(e)}
    finally:
        conn.close()
