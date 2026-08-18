# Manual técnico - TFM IoT MVP

## Arquitectura

El sistema sigue una arquitectura modular con cinco capas principales:

1. **Generación de datos**: Scripts que producen datos sintéticos controlados
2. **Modelos**: IsolationForest, Baseline Z-Score, Autoencoder CNN
3. **API REST**: FastAPI con endpoints de predicción y consulta
4. **Dashboard**: Streamlit para visualización interactiva
5. **Persistencia**: SQLite para historial de predicciones

## Módulos

### src/config.py
Configuración centralizada con paths relativos (pathlib).
Variable de entorno: `API_URL` (default: http://127.0.0.1:8000).

### src/sensor_data.py
Generación de datos de sensores con 5 variables + etiqueta.
- 5500 registros, ~5% anomalías
- Partición: 60% train, 20% val, 20% test (orden temporal)
- Estandarización con StandardScaler

### src/sensor_model.py
- `SensorAnomalyDetector`: IsolationForest con score normalizado
- `BaselineZScore`: Modelo basado en z-score como baseline
- Umbral calculado con datos de validación

### src/thermal_data.py
Generación de imágenes térmicas sintéticas 32x32.
- 400 train normal, 100 val normal, 100 test normal, 100 test anomaly
- Tipos de anomalía: hot spot, asimetría, sobrecalentamiento

### src/thermal_model.py
Autoencoder convolucional con TensorFlow/Keras.
- Arquitectura: Conv2D + MaxPooling + UpSampling + Conv2D
- Entrenamiento solo con imágenes normales
- EarlyStopping con restore_best_weights
- Umbral: percentil 95 de errores de validación

### src/fusion.py
Fusión tardía: `global_score = w1 * sensor_score + w2 * thermal_score`
- Pesos configurables (deben sumar 1)
- Explicación de contribución por modalidad

### src/database.py
SQLite con tabla `predictions`.
- Columnas: id, created_at, prediction_type, sensor_score, thermal_score, global_score, classification, details

## API

Framework: FastAPI con documentación automática en /docs.
Endpoints implementados en `api/main.py`.
Validación con Pydantic en `api/schemas.py`.
Servicios en `api/services.py`.

## Dashboard

Framework: Streamlit.
7 pestañas con formularios, carga de archivos y visualización.
Consume la API mediante requests HTTP.

## Pruebas

Framework: Pytest con TestClient de FastAPI.
31 pruebas unitarias y de integración.

## Reproducibilidad

- Semilla aleatoria: `RANDOM_SEED = 42`
- Todas las particiones usan la misma semilla
- Entrenamiento y evaluación separados
- Validación y prueba no contaminan el entrenamiento

## Formato de datos

### Sensor input (JSON)
```json
{
  "temperature": 72.5,
  "vibration": 2.1,
  "pressure": 101.3,
  "current": 8.5,
  "rpm": 1450
}
```

### Therman input
multipart/form-data con campo `file` (PNG/JPG).

### Fusion input
multipart/form-data con campos numéricos y archivo de imagen.
