import logging
import sys
from datetime import datetime
from pathlib import Path
from fastapi import FastAPI, File, UploadFile, Form, HTTPException, Query
from contextlib import asynccontextmanager


from iot_anomaly.config import ensure_dirs
from iot_anomaly.logging_config import setup_logging
from iot_anomaly.storage import get_database_status
from iot_anomaly.evaluation import load_metrics
from iot_anomaly.fusion import validate_weights
from iot_anomaly.api.dependencies import load_models, sensor_detector, thermal_detector
from iot_anomaly.api.schemas import (
    SensorInput, PredictionResponse, HealthResponse,
    MetricsResponse, DeleteResponse,
)
from iot_anomaly.api.services import (
    predict_sensor, predict_thermal, predict_fusion,
    get_history, clear_history,
)

logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_dirs()
    setup_logging()
    logger.info("Starting API server")
    app.state.sensor_loaded, app.state.thermal_loaded = load_models()
    yield
    logger.info("Shutting down API server")

app = FastAPI(
    title="TFM IoT - API de Detección de Anomalías",
    description="API del prototipo para detección de anomalías IoT mediante ML y Data Engineering",
    version="1.0.0",
    lifespan=lifespan,
)

@app.get("/", tags=["General"])
async def root():
    return {
        "app": "TFM IoT Anomaly Detection API",
        "version": "1.0.0",
        "docs": "/docs",
    }

@app.get("/health", response_model=HealthResponse, tags=["General"])
async def health():
    db_status = get_database_status()
    return HealthResponse(
        api_status="healthy",
        sensor_model_loaded=getattr(app.state, "sensor_loaded", False),
        thermal_model_loaded=getattr(app.state, "thermal_loaded", False),
        database_status=db_status["status"],
    )

@app.get("/model-info", tags=["General"])
async def model_info():
    return {
        "sensor_model": {
            "type": "IsolationForest",
            "loaded": getattr(app.state, "sensor_loaded", False),
            "library": "scikit-learn",
        },
        "thermal_model": {
            "type": "AutoencoderCNN",
            "loaded": getattr(app.state, "thermal_loaded", False),
            "library": "TensorFlow/Keras",
            "input_shape": "32x32x1",
        },
        "fusion": {
            "type": "Late fusion (weighted average)",
            "default_weights": {"sensor": 0.5, "thermal": 0.5},
            "default_threshold": 0.5,
        },
    }

@app.get("/metrics", response_model=MetricsResponse, tags=["Metrics"])
async def get_metrics():
    iso = load_metrics("isolation_forest")
    baseline = load_metrics("baseline_zscore")
    thermal = load_metrics("thermal_autoencoder")
    return MetricsResponse(
        isolation_forest=iso,
        baseline_zscore=baseline,
        thermal_autoencoder=thermal,
        fusion_config={"sensor_weight": 0.5, "thermal_weight": 0.5, "threshold": 0.5},
    )

@app.get("/predictions", tags=["Predictions"])
async def get_predictions(limit: int = Query(100, ge=1, le=1000)):
    return get_history(limit)

@app.delete("/predictions", response_model=DeleteResponse, tags=["Predictions"])
async def delete_all_predictions():
    clear_history()
    return DeleteResponse(message="All predictions deleted", deleted_count=0)

@app.post("/predict/sensor", response_model=PredictionResponse, tags=["Prediction"])
async def predict_sensor_endpoint(data: SensorInput):
    if not getattr(app.state, "sensor_loaded", False):
        raise HTTPException(503, detail="Sensor model not loaded. Train models first.")
    try:
        result = predict_sensor(data.model_dump(), sensor_detector)
        result["created_at"] = datetime.utcnow().isoformat()
        return result
    except FileNotFoundError as e:
        raise HTTPException(503, detail=str(e))
    except Exception as e:
        logger.exception("Sensor prediction failed")
        raise HTTPException(500, detail=str(e))

@app.post("/predict/thermal", tags=["Prediction"])
async def predict_thermal_endpoint(file: UploadFile = File(...)):
    if not getattr(app.state, "thermal_loaded", False):
        raise HTTPException(503, detail="Thermal model not loaded. Train models first.")
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, detail="File must be an image")
    try:
        contents = await file.read()
        result = predict_thermal(contents, thermal_detector)
        result["created_at"] = datetime.utcnow().isoformat()
        return result
    except Exception as e:
        logger.exception("Thermal prediction failed")
        raise HTTPException(500, detail=str(e))

@app.post("/predict/fusion", tags=["Prediction"])
async def predict_fusion_endpoint(
    file: UploadFile = File(...),
    temperature: float = Form(...),
    vibration: float = Form(...),
    pressure: float = Form(...),
    current: float = Form(...),
    rpm: float = Form(...),
    sensor_weight: float = Form(0.5),
    thermal_weight: float = Form(0.5),
    global_threshold: float = Form(0.5),
):
    if not getattr(app.state, "sensor_loaded", False) or not getattr(app.state, "thermal_loaded", False):
        raise HTTPException(503, detail="Both models must be loaded")
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, detail="File must be an image")
    try:
        validate_weights(sensor_weight, thermal_weight)
    except ValueError as e:
        raise HTTPException(400, detail=str(e))

    try:
        contents = await file.read()
        sensor_data = {
            "temperature": temperature,
            "vibration": vibration,
            "pressure": pressure,
            "current": current,
            "rpm": rpm,
        }
        result = predict_fusion(
            sensor_data, contents,
            sensor_detector, thermal_detector,
            sensor_weight=sensor_weight,
            thermal_weight=thermal_weight,
            global_threshold=global_threshold,
        )
        result["created_at"] = datetime.utcnow().isoformat()
        return result
    except Exception as e:
        logger.exception("Fusion prediction failed")
        raise HTTPException(500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("iot_anomaly.api.main:app", host="127.0.0.1", port=8000, reload=False)
