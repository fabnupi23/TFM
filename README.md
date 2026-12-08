# IoT Anomaly Detection — Sensors + Thermal Imaging

[![CI](https://github.com/fabnupi23/TFM/actions/workflows/ci.yml/badge.svg)](https://github.com/fabnupi23/TFM/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Multimodal anomaly detection for industrial IoT equipment. The system scores
**sensor telemetry** (temperature, vibration, pressure, current, RPM) and
**thermal images** independently, fuses both signals, and serves the
result through a REST API and an interactive dashboard.

> Built as the Master's thesis (TFM) of the MSc in Artificial Intelligence &
> Data Engineering, then hardened into a production-style codebase.
> 🇪🇸 [Resumen en español](README.es.md)

---

## Highlights

- **Two unsupervised detectors + baseline**: Isolation Forest and a z-score
  baseline for telemetry, and a convolutional autoencoder for 32×32 thermal images.
  All are trained on *normal* data only, so no labelled failures are needed.
- **Calibrated, comparable scores**: every model maps its raw score to `[0, 1]`
  with a logistic calibrator centred on the 99th percentile of *held-out normal*
  data. As a result, `0.5` is always the decision threshold, the expected false-positive
  rate is about 1 %, and sensor and thermal scores can be fused directly ([details](docs/model-card.md#score-calibration)).
- **Late fusion** with configurable weights and an explanation of which
  modality drove the decision.
- **Production-style API**: FastAPI app factory, dependency injection, typed
  schemas, API-key protection for destructive endpoints, upload limits, and error
  handling that never leaks internals.
- **Reproducible pipeline**: deterministic data generation and training. Two runs
  give identical metrics, and a test checks it across processes.
- **Quality gates**: 100+ tests (unit + integration on really trained models),
  99 % coverage, ruff, mypy and pre-commit hooks, plus GitHub Actions CI with a
  Docker build.

## Architecture

```mermaid
flowchart LR
    subgraph Training["Offline training (iot-anomaly-train)"]
        G1[Synthetic telemetry<br/>generator] --> S1[Split + scaler<br/>normal data only]
        G2[Synthetic thermal<br/>image generator] --> S2[Normal train / val<br/>images]
        S1 --> M1[Isolation Forest<br/>+ z-score baseline]
        S2 --> M2[Conv. autoencoder]
        M1 & M2 --> C[Calibrate threshold<br/>p99 of normal validation]
        C --> A[(artifacts/<br/>models · metrics · figures)]
    end

    subgraph Serving["Online serving"]
        U[Client / Dashboard] -->|REST| API[FastAPI]
        API --> R[Model registry]
        A -. loaded at start-up .-> R
        R --> F[Late fusion]
        API --> DB[(SQLite<br/>prediction history)]
    end
```

More detail, including the request sequence, layering and design decisions, is in [docs/architecture.md](docs/architecture.md).

## Results

Test set: 1,100 telemetry readings (52 anomalies) and 200 thermal images
(100 anomalous). Threshold: p99 of normal validation scores.

| Model | Modality | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR |
|---|---|---|---|---|---|---|---|
| Conv. autoencoder | Thermal | 0.980 | 1.000 | **0.990** | 1.000 | 1.000 | 2.0 % |
| Z-score baseline | Sensors | 0.812 | 1.000 | **0.897** | 1.000 | 1.000 | 1.1 % |
| Isolation Forest | Sensors | 0.846 | 0.423 | 0.564 | 0.970 | 0.771 | 0.4 % |

**How to read these numbers honestly**

- The data is **synthetic**, and the failure modes are mostly shifts in a single
  variable. That is why a simple z-score separates them perfectly and *outperforms*
  Isolation Forest. The baseline is kept precisely to expose this.
- Perfect ROC-AUC values show that the synthetic anomalies are easy to rank. They are not
  an estimate of real-world performance. See [limitations](docs/model-card.md#limitations).
- Version 1.0 of this project reported lower F1 scores because of a threshold bug
  that this version fixes. See the [CHANGELOG](CHANGELOG.md).

<p align="center">
  <img src="artifacts/figures/thermal_reconstruction_examples.png" width="62%" alt="Autoencoder reconstructions: normal images are reconstructed well, anomalies are not">
</p>
<p align="center">
  <img src="artifacts/figures/sensor_roc_pr_curves.png" width="48%" alt="Isolation Forest ROC and PR curves">
  <img src="artifacts/figures/thermal_error_distribution.png" width="48%" alt="Reconstruction error distribution with calibrated threshold">
</p>

## Quick start

### Option A — Docker (one command)

```bash
cp .env.example .env              # optional: set IOT_API_KEY
docker compose up --build
```

- API docs (Swagger UI): <http://localhost:8000/docs>
- Dashboard: <http://localhost:8501>

The `trainer` service trains the models on first start (about 1 minute on CPU) and
stores them in a Docker volume.

### Option B — Local Python (3.11+)

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dashboard,dev]"
iot-anomaly-train                                    # data + models + metrics + figures
uvicorn iot_anomaly.api.main:app --reload            # http://127.0.0.1:8000/docs
streamlit run dashboard/app.py                       # second terminal
```

On Windows, the `.bat` helpers (`setup_project.bat`, `train_models.bat`,
`run_all.bat`, …) wrap the same commands. With `make`, run `make help`.

## API

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness/readiness: models loaded, database status |
| `GET` | `/model-info` | Loaded models and their calibration |
| `GET` | `/metrics` | Offline evaluation metrics |
| `POST` | `/predict/sensor` | Score one telemetry reading (JSON) |
| `POST` | `/predict/thermal` | Score one thermal image (multipart upload) |
| `POST` | `/predict/fusion` | Score both modalities and fuse them |
| `GET` | `/predictions?limit=100` | Prediction history (newest first) |
| `DELETE` | `/predictions` | Clear the history. Requires the `X-API-Key` header |

```bash
curl -X POST http://localhost:8000/predict/sensor \
  -H "Content-Type: application/json" \
  -d '{"temperature": 95, "vibration": 4.5, "pressure": 92, "current": 12, "rpm": 1700}'
```

```json
{
  "prediction_id": 1,
  "created_at": "2026-12-07T19:23:01.179000+00:00",
  "classification": "anomaly",
  "is_anomaly": true,
  "decision_threshold": 0.5,
  "prediction_type": "sensor",
  "model": "IsolationForest",
  "sensor_score": 0.957,
  "input": {"temperature": 95.0, "vibration": 4.5, "pressure": 92.0, "current": 12.0, "rpm": 1700.0}
}
```

Full reference, with error codes and examples for every endpoint: [docs/api.md](docs/api.md).

## Configuration

All settings are environment variables with the `IOT_` prefix, read from the environment or from `.env`.
See [.env.example](.env.example).

| Variable | Default | Purpose |
|---|---|---|
| `IOT_API_KEY` | *(unset)* | Enables `DELETE /predictions`. Blank means the endpoint is disabled; minimum 12 characters |
| `IOT_THRESHOLD_PERCENTILE` | `99` | Percentile of normal validation scores used as threshold |
| `IOT_FUSION_SENSOR_WEIGHT` / `_THERMAL_WEIGHT` / `_THRESHOLD` | `0.5` | Fusion defaults |
| `IOT_MAX_UPLOAD_BYTES` | `2097152` | Maximum image upload size |
| `IOT_DATA_DIR` / `IOT_ARTIFACTS_DIR` / `IOT_DB_PATH` | `./data`, `./artifacts` | Storage locations |

## Project structure

```
├── src/iot_anomaly/
│   ├── api/            # FastAPI: app factory, routers, schemas, DI, API-key security
│   ├── data/           # synthetic telemetry + thermal generators, image decoding
│   ├── models/         # calibrated detectors (base, sensor, thermal)
│   ├── training/       # training/evaluation pipeline (CLI: iot-anomaly-train)
│   ├── config.py       # typed settings (pydantic-settings)
│   ├── evaluation.py   # metrics + persistence
│   ├── fusion.py       # late fusion
│   ├── storage.py      # prediction repository (SQLite)
│   └── visualization.py
├── dashboard/app.py    # Streamlit UI
├── tests/              # unit/ and integration/ (pytest)
├── artifacts/          # versioned metrics/ and figures/ (models are generated)
├── docs/               # architecture, API, model card, academic material
├── Dockerfile · docker-compose.yml · Makefile
└── .github/workflows/ci.yml
```

## Development

```bash
make check        # ruff + mypy + pytest with coverage (what CI runs)
pre-commit install
```

The integration tests train the real pipeline on a reduced dataset once per session
(about 1 minute), then exercise every endpoint against those models.

## Limitations and roadmap

- **Synthetic data only.** No measurements from physical equipment yet.
- **Average-based fusion dilutes single-modality anomalies.** A clear thermal
  anomaly combined with a very normal sensor reading lands near the threshold.
  A max-rule or learned fusion is future work.
- **SQLite** is fine for a single instance. The repository layer is the seam for PostgreSQL.
- **Roadmap:** MQTT/Kafka ingestion, sequence models (LSTM/Transformer) for
  temporal context, MLflow model registry, drift monitoring, OAuth2 for users.

See the [model card](docs/model-card.md) for the full discussion.

## Academic context

This repository is the software deliverable of a Master's thesis. The
original academic drafts and manuals (in Spanish) are in
[docs/academic/](docs/academic/), and the exact code that accompanied them is tagged
`v1.0-academic-original`.

## License

[MIT](LICENSE) © Fabián Núñez
