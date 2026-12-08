import sqlite3
from datetime import datetime

import pytest

from iot_anomaly.storage import PredictionRepository


@pytest.fixture
def repo(tmp_path):
    repository = PredictionRepository(tmp_path / "db" / "predictions.db")
    repository.init_schema()
    return repository


def test_add_and_list(repo):
    record = repo.add("sensor", "anomaly", sensor_score=0.9, details={"input": {"rpm": 1}})
    assert record.id == 1
    assert datetime.fromisoformat(record.created_at).tzinfo is not None
    (stored,) = repo.list()
    assert stored == record


def test_list_is_newest_first_and_respects_limit(repo):
    for i in range(5):
        repo.add("thermal", "normal", thermal_score=i / 10)
    records = repo.list(limit=3)
    assert [r.id for r in records] == [5, 4, 3]


def test_clear_returns_deleted_count(repo):
    for _ in range(3):
        repo.add("fusion", "normal", global_score=0.1)
    assert repo.clear() == 3
    assert repo.count() == 0
    assert repo.clear() == 0


def test_schema_rejects_invalid_values(repo):
    with pytest.raises(sqlite3.IntegrityError):
        repo.add("unknown", "normal")
    with pytest.raises(sqlite3.IntegrityError):
        repo.add("sensor", "maybe")
    assert repo.count() == 0  # failed inserts are rolled back


def test_init_schema_is_idempotent(repo):
    repo.add("sensor", "normal")
    repo.init_schema()
    assert repo.count() == 1


def test_health(repo, tmp_path):
    assert repo.is_healthy()
    broken = PredictionRepository(tmp_path / "missing-table.db")
    assert not broken.is_healthy()
