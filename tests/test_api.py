import pytest
from fastapi.testclient import TestClient
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from api.main import app
from src.config import ensure_dirs
from src.database import init_db

client = TestClient(app)

class TestAPI:
    @pytest.fixture(autouse=True)
    def setup(self):
        ensure_dirs()
        init_db()

    def test_root(self):
        r = client.get("/")
        assert r.status_code == 200
        assert "app" in r.json()

    def test_health(self):
        r = client.get("/health")
        assert r.status_code == 200
        data = r.json()
        assert "api_status" in data

    def test_model_info(self):
        r = client.get("/model-info")
        assert r.status_code == 200
        data = r.json()
        assert "sensor_model" in data
        assert "thermal_model" in data

    def test_metrics(self):
        r = client.get("/metrics")
        assert r.status_code == 200
        data = r.json()
        assert "fusion_config" in data

    def test_predictions_empty(self):
        r = client.get("/predictions")
        assert r.status_code == 200
        assert isinstance(r.json(), list)

    def test_delete_predictions(self):
        r = client.delete("/predictions")
        assert r.status_code == 200
        assert "deleted_count" in r.json()

    def test_predict_sensor_no_model(self):
        r = client.post("/predict/sensor", json={
            "temperature": 72.5, "vibration": 2.1,
            "pressure": 101.3, "current": 8.5, "rpm": 1450,
        })
        assert r.status_code in (200, 503)

    def test_predict_sensor_invalid(self):
        r = client.post("/predict/sensor", json={"temperature": -1, "vibration": 0, "pressure": 0, "current": 0, "rpm": 0})
        assert r.status_code == 422

    def test_predict_thermal_no_file(self):
        r = client.post("/predict/thermal")
        assert r.status_code == 422
