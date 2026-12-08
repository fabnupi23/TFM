"""Prediction history persistence (repository pattern over SQLite).

The repository is the only module that knows about SQL, so swapping SQLite for
PostgreSQL only requires a new implementation of :class:`PredictionRepository`.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at      TEXT    NOT NULL,
    prediction_type TEXT    NOT NULL CHECK (prediction_type IN ('sensor', 'thermal', 'fusion')),
    sensor_score    REAL,
    thermal_score   REAL,
    global_score    REAL,
    classification  TEXT    NOT NULL CHECK (classification IN ('normal', 'anomaly')),
    details         TEXT
);
CREATE INDEX IF NOT EXISTS idx_predictions_created_at ON predictions (created_at);
"""

_COLUMNS = (
    "id, created_at, prediction_type, sensor_score, thermal_score, "
    "global_score, classification, details"
)


@dataclass(frozen=True)
class PredictionRecord:
    id: int
    created_at: str
    prediction_type: str
    classification: str
    sensor_score: float | None = None
    thermal_score: float | None = None
    global_score: float | None = None
    details: dict[str, Any] = field(default_factory=dict)


class PredictionRepository:
    """CRUD operations on the ``predictions`` table."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Open a connection, commit on success, roll back on error, always close."""
        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            yield conn

    def init_schema(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_SCHEMA)
        logger.info("Prediction store ready at %s", self.db_path)

    def add(
        self,
        prediction_type: str,
        classification: str,
        sensor_score: float | None = None,
        thermal_score: float | None = None,
        global_score: float | None = None,
        details: dict[str, Any] | None = None,
    ) -> PredictionRecord:
        created_at = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            cursor = conn.execute(
                "INSERT INTO predictions (created_at, prediction_type, sensor_score, "
                "thermal_score, global_score, classification, details) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    created_at,
                    prediction_type,
                    sensor_score,
                    thermal_score,
                    global_score,
                    classification,
                    json.dumps(details) if details else None,
                ),
            )
            new_id = cursor.lastrowid
        if new_id is None:  # pragma: no cover - sqlite always sets it on INSERT
            raise RuntimeError("Insert did not return an id")
        return PredictionRecord(
            id=new_id,
            created_at=created_at,
            prediction_type=prediction_type,
            classification=classification,
            sensor_score=sensor_score,
            thermal_score=thermal_score,
            global_score=global_score,
            details=details or {},
        )

    def list(self, limit: int = 100) -> list[PredictionRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT {_COLUMNS} FROM predictions ORDER BY id DESC LIMIT ?",  # noqa: S608
                (limit,),
            ).fetchall()
        return [
            PredictionRecord(
                id=r[0],
                created_at=r[1],
                prediction_type=r[2],
                sensor_score=r[3],
                thermal_score=r[4],
                global_score=r[5],
                classification=r[6],
                details=json.loads(r[7]) if r[7] else {},
            )
            for r in rows
        ]

    def clear(self) -> int:
        """Delete every prediction and return how many rows were removed."""
        with self._connect() as conn:
            deleted = conn.execute("DELETE FROM predictions").rowcount
        logger.info("Deleted %d predictions", deleted)
        return deleted

    def count(self) -> int:
        with self._connect() as conn:
            (n,) = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()
        return int(n)

    def is_healthy(self) -> bool:
        try:
            self.count()
        except sqlite3.Error:
            logger.exception("Prediction store health check failed")
            return False
        return True
