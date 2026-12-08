# syntax=docker/dockerfile:1

# ---------------------------------------------------------------- build stage
FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN python -m venv /opt/venv \
 && /opt/venv/bin/pip install ".[dashboard]"

# -------------------------------------------------------------- runtime stage
FROM python:3.12-slim

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    IOT_DATA_DIR=/app/data \
    IOT_ARTIFACTS_DIR=/app/artifacts

RUN useradd --create-home --uid 1000 app
WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY dashboard ./dashboard
COPY artifacts/metrics ./artifacts/metrics
COPY artifacts/figures ./artifacts/figures
RUN mkdir -p data artifacts/models artifacts/logs \
 && chown -R app:app /app

USER app
EXPOSE 8000 8501

# Default: serve the API. docker-compose.yml also runs the trainer and the dashboard.
CMD ["uvicorn", "iot_anomaly.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
