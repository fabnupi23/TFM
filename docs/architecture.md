# Architecture

## Goals and constraints

| Goal | How it is addressed |
|---|---|
| Detect equipment faults without labelled failures | Unsupervised detectors trained on normal data only |
| Combine heterogeneous signals | Per-modality calibrated scores in `[0, 1]`, combined by late fusion |
| Reproducible research | Seeded generators, deterministic training, versioned metrics, lock file |
| Serve predictions to other systems | Stateless REST API; models loaded once at start-up |
| Keep it simple to run | One `docker compose up`; SQLite; CPU-only |

## Layers

```mermaid
flowchart TB
    subgraph Presentation
        D[Streamlit dashboard]
        SW[Swagger UI / API clients]
    end
    subgraph API["API layer — iot_anomaly.api"]
        RT[routers.py<br/>HTTP, validation, status codes]
        SEC[security.py<br/>X-API-Key]
        DEP[dependencies.py<br/>DI: settings, registry, repository]
        SV[services.py<br/>use cases, no FastAPI imports]
    end
    subgraph Domain["Domain — iot_anomaly"]
        MD[models/<br/>CalibratedDetector · IsolationForest · Z-score · Autoencoder]
        FU[fusion.py]
        DA[data/<br/>generators · image decoding]
    end
    subgraph Infra["Infrastructure"]
        ST[storage.py<br/>PredictionRepository → SQLite]
        ART[(artifacts/models)]
        CFG[config.py<br/>pydantic-settings, IOT_*]
    end
    D & SW --> RT
    RT --> SEC & DEP & SV
    SV --> MD & FU & DA & ST
    DEP --> ART
    DEP --> CFG
```

Dependencies point inwards. `services.py` holds the use cases and knows nothing
about HTTP, and `storage.py` is the only module that contains SQL.

## Request flow — `POST /predict/fusion`

```mermaid
sequenceDiagram
    participant C as Client
    participant R as Router
    participant S as Service
    participant SD as Sensor detector
    participant TD as Thermal detector
    participant F as Fusion
    participant DB as Repository
    C->>R: multipart (image + 5 readings + weights)
    R->>R: validate ranges, weights sum to 1,<br/>content-type, size ≤ limit
    R->>S: predict_fusion(...)
    S->>SD: predict_score(reading)
    SD-->>S: sensor_score ∈ [0,1]
    S->>TD: decode image → reconstruct → predict_score
    TD-->>S: thermal_score ∈ [0,1], reconstruction
    S->>F: fuse_scores(weights, threshold)
    F-->>S: global score, decision, explanation
    S->>DB: add("fusion", ...)
    S-->>R: FusionPrediction
    R-->>C: 200 JSON
```

## Training pipeline

```mermaid
flowchart LR
    A[generate_sensor_data<br/>5,500 rows, 5 % anomalies] --> B[sequential split<br/>60 / 20 / 20]
    B --> C[fit scaler + model<br/>on NORMAL train rows]
    C --> D[calibrate on<br/>NORMAL validation rows]
    D --> E[evaluate on test<br/>metrics + figures]
    F[generate_thermal_dataset<br/>400 / 100 / 100+100 images] --> G[fit autoencoder<br/>normal train, early stopping]
    G --> H[calibrate on<br/>normal validation images]
    H --> E
    E --> I[(artifacts/)]
```

## Design decisions

| Decision | Rationale | Trade-off |
|---|---|---|
| Logistic calibration centred on p99 of normal validation scores | Batch-independent, comparable across models, explicit FPR target, no labels needed | Assumes the validation set is representative of normal operation |
| Threshold fitted on **validation**, not training data | Training scores are optimistically low (the model has already seen those points) | Requires a held-out normal split |
| Late fusion (weighted average) | Simple, explainable, and each modality can be trained and deployed separately | Dilutes anomalies present in only one modality (see model card) |
| Scaler stored inside the model artifact | Model and preprocessing cannot drift apart | Artifact format bumped to v2; v1 artifacts are rejected with a clear error |
| App factory + DI through `app.state` | Tests inject their own settings, models and database | Slightly more indirection than module globals |
| Synchronous (`def`) inference endpoints | CPU-bound TensorFlow and scikit-learn calls run in the thread pool instead of blocking the event loop | Concurrency is bounded by the thread pool size |
| API key only on destructive endpoint, fail-closed | Prevents anonymous deletion of history; if no key is configured the endpoint is disabled | Not user authentication (OAuth2 is on the roadmap) |
| SQLite behind a repository | Zero-ops for a single instance; the repository is the seam for PostgreSQL | Not suitable for multiple writers at scale |
| `joblib` (pickle) artifacts | Standard for scikit-learn | Only load artifacts produced by this project; never load untrusted files |

## Data model

```mermaid
erDiagram
    PREDICTIONS {
        INTEGER id PK
        TEXT created_at "ISO-8601, UTC"
        TEXT prediction_type "sensor | thermal | fusion"
        REAL sensor_score "nullable"
        REAL thermal_score "nullable"
        REAL global_score "nullable (fusion only)"
        TEXT classification "normal | anomaly"
        TEXT details "JSON: input, explanation, reconstruction error"
    }
```

## Deployment

```mermaid
flowchart LR
    subgraph compose["docker compose"]
        T[trainer<br/>runs once] -->|writes| V[(volume: models)]
        V --> API[api :8000<br/>healthcheck /health]
        API --> DASH[dashboard :8501]
    end
    User((User)) --> DASH
    User --> API
```

All three services use the same image. The API container runs as a non-root user.
