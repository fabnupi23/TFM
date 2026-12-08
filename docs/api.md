# API reference

The interactive OpenAPI documentation is served at `/docs` (Swagger UI) and
`/redoc` while the API is running. This page summarises the contract.

Base URL (local): `http://127.0.0.1:8000`

## Conventions

- Every score is a **calibrated** value in `[0, 1]`. A score above `0.5` (the
  `decision_threshold`) means anomaly.
- Timestamps are ISO-8601 in UTC.
- Error responses have the shape `{"detail": "..."}`. FastAPI validation errors (422) return
  a list of field errors.

## Endpoints

### `GET /health`

```json
{"api_status": "healthy", "version": "2.0.0", "sensor_model_loaded": true,
 "thermal_model_loaded": true, "database_status": "ok"}
```

`api_status` is `degraded` if a model is not loaded or the database is unreachable.

### `GET /model-info`

Returns the model types, whether each one is loaded, and its calibration
(`threshold`, `scale`, `percentile`), along with the fusion defaults.

### `GET /metrics`

Returns the offline evaluation metrics produced by the training pipeline, as stored in `artifacts/metrics/*.json`.

### `POST /predict/sensor`

Request (JSON). Values outside the ranges below are rejected with 422.

| Field | Unit | Range |
|---|---|---|
| `temperature` | °C | 0 – 200 |
| `vibration` | mm/s | 0 – 50 |
| `pressure` | kPa | 0 – 200 |
| `current` | A | 0 – 50 |
| `rpm` | rev/min | 0 – 5000 |

```bash
curl -X POST localhost:8000/predict/sensor -H "Content-Type: application/json" \
  -d '{"temperature":70.5,"vibration":1.2,"pressure":100.2,"current":5.1,"rpm":1420}'
```

Response fields: `prediction_id`, `created_at`, `classification`, `is_anomaly`,
`decision_threshold`, `sensor_score`, `model`, `input`.

### `POST /predict/thermal`

Multipart upload with the field `file`, containing a PNG or JPEG image. Any size or colour is
accepted; the image is converted to grayscale and resized to 32×32.

```bash
curl -X POST localhost:8000/predict/thermal -F "file=@data/thermal/test_anomaly/0000.png"
```

Response fields:

- `thermal_score` and `reconstruction_error`.
- `reconstruction_error_threshold` (the raw MSE threshold).
- `images.original_b64`, `images.reconstruction_b64` and `images.difference_b64`: base64-encoded PNGs.

### `POST /predict/fusion`

Multipart form with `file` plus `temperature`, `vibration`, `pressure`,
`current` and `rpm` (same ranges as above). Optional fields: `sensor_weight`, `thermal_weight`
and `global_threshold`, all in `[0, 1]`. The two weights must sum to 1. The defaults come from
`IOT_FUSION_*`.

```bash
curl -X POST localhost:8000/predict/fusion \
  -F "file=@data/thermal/test_normal/0000.png" \
  -F temperature=70.5 -F vibration=1.2 -F pressure=100.2 -F current=5.1 -F rpm=1420 \
  -F sensor_weight=0.6 -F thermal_weight=0.4
```

Response fields:

- `sensor_score`, `thermal_score` and `global_score`.
- `sensor_weight`, `thermal_weight`, `classification` and `dominant_modality`.
- `explanation` and `thermal_images`.

### `GET /predictions?limit=100`

Prediction history, newest first. `limit` must be between 1 and 1000.

### `DELETE /predictions`

Deletes the whole history. Requires the header `X-API-Key: <IOT_API_KEY>`.

```bash
curl -X DELETE localhost:8000/predictions -H "X-API-Key: $IOT_API_KEY"
# {"message": "Prediction history deleted", "deleted_count": 42}
```

## Error codes

| Code | When |
|---|---|
| 400 | The file is empty or cannot be decoded as an image |
| 401 | `X-API-Key` is missing or wrong |
| 403 | Administrative endpoints are disabled because `IOT_API_KEY` is not set |
| 413 | The upload is larger than `IOT_MAX_UPLOAD_BYTES` (default 2 MiB) |
| 415 | The upload's content type is not `image/*` |
| 422 | Request validation failed: ranges, missing fields, or weights that do not sum to 1 |
| 503 | The required model is not loaded (run `iot-anomaly-train`) |
| 500 | Unexpected error. Details are logged server-side and never returned to the client |
