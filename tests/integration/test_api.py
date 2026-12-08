"""REST API tests against real (small) trained models."""

import pytest

from tests.conftest import API_KEY, png_bytes

NORMAL_READING = {
    "temperature": 70.5,
    "vibration": 1.2,
    "pressure": 100.2,
    "current": 5.1,
    "rpm": 1420,
}
ANOMALOUS_READING = {
    "temperature": 95.0,
    "vibration": 4.5,
    "pressure": 92.0,
    "current": 12.0,
    "rpm": 1700,
}


def _image(kind=None, seed=999):
    return {"file": ("img.png", png_bytes(kind, seed), "image/png")}


# ------------------------------------------------------------------ general


def test_root(client):
    body = client.get("/").json()
    assert body["docs"] == "/docs"


def test_health_with_models(client):
    body = client.get("/health").json()
    assert body == {
        "api_status": "healthy",
        "version": body["version"],
        "sensor_model_loaded": True,
        "thermal_model_loaded": True,
        "database_status": "ok",
    }


def test_health_without_models_is_degraded(untrained_client):
    body = untrained_client.get("/health").json()
    assert body["api_status"] == "degraded"
    assert not body["sensor_model_loaded"] and not body["thermal_model_loaded"]


def test_model_info_exposes_calibration(client):
    body = client.get("/model-info").json()
    calibration = body["sensor_model"]["calibration"]
    assert calibration["percentile"] == 99.0
    assert body["thermal_model"]["loaded"] is True


def test_metrics(client):
    body = client.get("/metrics").json()
    assert body["thermal_autoencoder"]["model"] == "thermal_autoencoder"
    assert body["fusion_config"]["threshold"] == 0.5


def test_openapi_documents_every_route(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/predict/sensor", "/predict/thermal", "/predict/fusion", "/predictions"} <= set(paths)


# -------------------------------------------------------------- predictions


def test_sensor_prediction_normal_and_anomalous(client):
    normal = client.post("/predict/sensor", json=NORMAL_READING)
    anomalous = client.post("/predict/sensor", json=ANOMALOUS_READING)
    assert normal.status_code == anomalous.status_code == 200
    assert normal.json()["classification"] == "normal"
    assert anomalous.json()["classification"] == "anomaly"
    assert anomalous.json()["sensor_score"] > normal.json()["sensor_score"]


@pytest.mark.parametrize(
    "payload",
    [
        {**NORMAL_READING, "temperature": -1},
        {**NORMAL_READING, "rpm": 99999},
        {k: v for k, v in NORMAL_READING.items() if k != "current"},
        {**NORMAL_READING, "pressure": "high"},
    ],
)
def test_sensor_prediction_validates_input(client, payload):
    assert client.post("/predict/sensor", json=payload).status_code == 422


def test_single_normal_thermal_image_is_not_flagged(client):
    """Regression for the critical bug: every uploaded image was classified as anomaly."""
    body = client.post("/predict/thermal", files=_image(None)).json()
    assert body["classification"] == "normal"
    assert body["thermal_score"] < 0.5
    assert set(body["images"]) == {"original_b64", "reconstruction_b64", "difference_b64"}


@pytest.mark.parametrize("kind", ["hotspot", "asymmetry", "overheat"])
def test_anomalous_thermal_images_are_flagged(client, kind):
    body = client.post("/predict/thermal", files=_image(kind)).json()
    assert body["classification"] == "anomaly"
    assert body["reconstruction_error"] > body["reconstruction_error_threshold"]


def test_thermal_rejects_invalid_uploads(client):
    bad = {"file": ("x.png", b"not an image", "image/png")}
    text = {"file": ("x.txt", b"hello", "text/plain")}
    empty = {"file": ("x.png", b"", "image/png")}
    assert client.post("/predict/thermal", files=bad).status_code == 400
    assert client.post("/predict/thermal", files=text).status_code == 415
    assert client.post("/predict/thermal", files=empty).status_code == 400
    assert client.post("/predict/thermal").status_code == 422


def test_thermal_rejects_oversized_uploads(client):
    huge = {"file": ("x.png", b"0" * (2 * 1024 * 1024 + 1), "image/png")}
    assert client.post("/predict/thermal", files=huge).status_code == 413


def test_fusion_prediction(client):
    response = client.post(
        "/predict/fusion",
        files=_image(None),
        data={**NORMAL_READING, "sensor_weight": 0.7, "thermal_weight": 0.3},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["classification"] == "normal"
    assert body["sensor_weight"] == 0.7
    assert body["global_score"] == pytest.approx(
        0.7 * body["sensor_score"] + 0.3 * body["thermal_score"]
    )


def test_fusion_reflects_a_thermal_anomaly(client):
    """A thermal anomaly raises the global score and dominates it.

    Note: with a weighted *average*, an anomaly present in only one modality can be
    diluted below the threshold by a strongly normal reading in the other one. This
    is a documented limitation of the fusion rule (see docs/model-card.md).
    """
    normal = client.post("/predict/fusion", files=_image(None), data=NORMAL_READING).json()
    hot = client.post("/predict/fusion", files=_image("hotspot"), data=NORMAL_READING).json()
    assert hot["global_score"] > normal["global_score"]
    assert hot["dominant_modality"] == "thermal"
    assert hot["thermal_score"] > 0.5


def test_fusion_flags_anomaly_when_thermal_weight_dominates(client):
    data = {**NORMAL_READING, "sensor_weight": 0.2, "thermal_weight": 0.8}
    body = client.post("/predict/fusion", files=_image("hotspot"), data=data).json()
    assert body["classification"] == "anomaly"


def test_fusion_rejects_weights_that_do_not_sum_to_one(client):
    data = {**NORMAL_READING, "sensor_weight": 0.9, "thermal_weight": 0.9}
    response = client.post("/predict/fusion", files=_image(None), data=data)
    assert response.status_code == 422
    assert "sum to 1" in response.json()["detail"]


def test_predictions_return_503_without_models(untrained_client):
    assert untrained_client.post("/predict/sensor", json=NORMAL_READING).status_code == 503
    assert untrained_client.post("/predict/thermal", files=_image()).status_code == 503


# ------------------------------------------------------------------ history


def test_history_records_every_prediction(client):
    client.post("/predict/sensor", json=NORMAL_READING)
    client.post("/predict/thermal", files=_image())
    client.post("/predict/fusion", files=_image(), data=NORMAL_READING)
    history = client.get("/predictions").json()
    assert [h["prediction_type"] for h in history] == ["fusion", "thermal", "sensor"]
    assert len(client.get("/predictions", params={"limit": 1}).json()) == 1
    assert client.get("/predictions", params={"limit": 0}).status_code == 422


def test_delete_requires_valid_api_key(client):
    client.post("/predict/sensor", json=NORMAL_READING)
    assert client.delete("/predictions").status_code == 401
    assert client.delete("/predictions", headers={"X-API-Key": "wrong"}).status_code == 401
    response = client.delete("/predictions", headers={"X-API-Key": API_KEY})
    assert response.json() == {"message": "Prediction history deleted", "deleted_count": 1}
    assert client.get("/predictions").json() == []


def test_delete_is_disabled_without_configured_key(trained_settings, tmp_path):
    from fastapi.testclient import TestClient

    from iot_anomaly.api.main import create_app

    s = trained_settings.model_copy(update={"api_key": None, "db_path": tmp_path / "p.db"})
    with TestClient(create_app(s)) as no_key_client:
        response = no_key_client.delete("/predictions", headers={"X-API-Key": "anything"})
    assert response.status_code == 403


# ------------------------------------------------------------------- errors


def test_unexpected_errors_do_not_leak_internals(client, monkeypatch):
    def boom(*_args, **_kwargs):
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr("iot_anomaly.api.services.predict_sensor", boom)
    from fastapi.testclient import TestClient

    no_raise = TestClient(client.app, raise_server_exceptions=False)
    response = no_raise.post("/predict/sensor", json=NORMAL_READING)
    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error"}


def test_domain_errors_map_to_http_codes(client, monkeypatch):
    from iot_anomaly.exceptions import DataValidationError, ModelNotFittedError

    for exc, code in ((DataValidationError("bad"), 400), (ModelNotFittedError("nope"), 503)):

        def raiser(*_args, _exc=exc, **_kwargs):
            raise _exc

        monkeypatch.setattr("iot_anomaly.api.services.predict_sensor", raiser)
        assert client.post("/predict/sensor", json=NORMAL_READING).status_code == code
