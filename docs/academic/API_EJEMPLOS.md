# Ejemplos de uso de la API

## Health check

```bash
curl http://127.0.0.1:8000/health
```

Respuesta:
```json
{
  "api_status": "healthy",
  "sensor_model_loaded": true,
  "thermal_model_loaded": true,
  "database_status": "ok"
}
```

## Predicción con sensores (normal)

```bash
curl -X POST http://127.0.0.1:8000/predict/sensor \
  -H "Content-Type: application/json" \
  -d '{"temperature": 70.5, "vibration": 1.2, "pressure": 100.2, "current": 5.1, "rpm": 1420}'
```

## Predicción con sensores (anómalo)

```bash
curl -X POST http://127.0.0.1:8000/predict/sensor \
  -H "Content-Type: application/json" \
  -d '{"temperature": 95.0, "vibration": 4.5, "pressure": 92.0, "current": 12.0, "rpm": 1700}'
```

## Predicción térmica

```bash
curl -X POST http://127.0.0.1:8000/predict/thermal \
  -F "file=@data/thermal/test_normal/0000.png"
```

## Fusión multimodal

```bash
curl -X POST http://127.0.0.1:8000/predict/fusion \
  -F "file=@data/thermal/test_normal/0000.png" \
  -F "temperature=70.5" \
  -F "vibration=1.2" \
  -F "pressure=100.2" \
  -F "current=5.1" \
  -F "rpm=1420" \
  -F "sensor_weight=0.5" \
  -F "thermal_weight=0.5" \
  -F "global_threshold=0.5"
```

## Consultar métricas

```bash
curl http://127.0.0.1:8000/metrics
```

## Consultar historial

```bash
curl http://127.0.0.1:8000/predictions
```

## Eliminar historial

```bash
curl -X DELETE http://127.0.0.1:8000/predictions
```

## Documentación interactiva

Abrir en navegador: http://127.0.0.1:8000/docs
