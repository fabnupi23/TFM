import pytest
from iot_anomaly.storage import init_db, save_prediction, get_predictions, delete_predictions

class TestDatabase:
    @pytest.fixture(autouse=True)
    def setup_db(self):
        init_db()
        delete_predictions()
        yield
        delete_predictions()

    def test_save_and_get(self):
        pid = save_prediction("sensor", "normal", sensor_score=0.1)
        assert pid > 0
        preds = get_predictions()
        assert len(preds) == 1
        assert preds[0]["prediction_type"] == "sensor"
        assert preds[0]["classification"] == "normal"

    def test_delete(self):
        save_prediction("sensor", "anomaly")
        delete_predictions()
        preds = get_predictions()
        assert len(preds) == 0

    def test_multiple_predictions(self):
        for i in range(5):
            save_prediction("sensor", "normal" if i % 2 == 0 else "anomaly")
        preds = get_predictions()
        assert len(preds) == 5
