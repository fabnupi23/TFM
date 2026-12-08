"""FastAPI application factory.

Run locally with::

    uvicorn iot_anomaly.api.main:app --reload
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from iot_anomaly import __version__
from iot_anomaly.api.dependencies import load_models
from iot_anomaly.api.routers import general, predictions
from iot_anomaly.config import Settings, get_settings
from iot_anomaly.exceptions import (
    DataValidationError,
    IoTAnomalyError,
    ModelNotFittedError,
    ModelNotFoundError,
)
from iot_anomaly.logging_config import setup_logging
from iot_anomaly.storage import PredictionRepository

logger = logging.getLogger(__name__)


def _register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(DataValidationError)
    async def _bad_input(_: Request, exc: DataValidationError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST, content={"detail": str(exc)})

    @app.exception_handler(ModelNotFoundError)
    @app.exception_handler(ModelNotFittedError)
    async def _model_unavailable(_: Request, exc: IoTAnomalyError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content={"detail": str(exc)}
        )

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, exc: Exception) -> JSONResponse:
        # Log the full traceback, but never leak internals to the client.
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "Internal server error"},
        )


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build a configured application (tests inject their own ``Settings``)."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        settings.ensure_dirs()
        setup_logging(settings.log_level, settings.logs_dir / "api.log")
        repository = PredictionRepository(settings.database_path)
        repository.init_schema()
        app.state.settings = settings
        app.state.repository = repository
        app.state.registry = load_models(settings)
        logger.info("API started (version %s)", __version__)
        yield
        logger.info("API stopped")

    app = FastAPI(
        title="IoT Anomaly Detection API",
        description=(
            "Multimodal anomaly detection for industrial IoT equipment: sensor telemetry "
            "(Isolation Forest), thermal images (convolutional autoencoder) and late fusion."
        ),
        version=__version__,
        lifespan=lifespan,
        license_info={"name": "MIT"},
    )
    _register_exception_handlers(app)
    app.include_router(general)
    app.include_router(predictions)
    return app


app = create_app()
