# TFM IoT MVP - Detección de anomalías IoT mediante Machine Learning y Data Engineering

Prototipo académico para la detección de anomalías en equipos IoT utilizando
datos de sensores numéricos e imágenes térmicas, con fusión multimodal.

## Tecnologías

- Python 3.11, scikit-learn, TensorFlow/Keras
- FastAPI (API REST), Streamlit (Dashboard)
- SQLite (persistencia)
- Pytest (pruebas)

## Instalación

```batch
setup_project.bat
```

O manualmente:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Generación de datos

```batch
generate_data.bat
```

## Entrenamiento

```batch
train_models.bat
```

## Ejecución

### API
```batch
run_api.bat
```
Swagger: http://127.0.0.1:8000/docs

### Dashboard
```batch
run_dashboard.bat
```

### Todo junto
```batch
run_all.bat
```

## Pruebas

```batch
run_tests.bat
```

## Verificación

```batch
verify_project.bat
```

## Estructura

```
TFM_IoT_MVP/
+-- api/              # API REST (FastAPI)
+-- dashboard/         # Dashboard (Streamlit)
+-- src/               # Módulos principales
+-- training/          # Scripts de entrenamiento
+-- scripts/           # Utilidades
+-- data/              # Datos generados
+-- artifacts/         # Modelos, métricas, figuras
+-- tests/             # Pruebas
```

## Resultados principales

| Modelo | Accuracy | F1 | ROC-AUC |
|--------|----------|-----|---------|
| Isolation Forest | 0.972 | 0.726 | 0.970 |
| Baseline Z-Score | 0.948 | 0.646 | 1.000 |
| Autoencoder CNN | 0.630 | 0.413 | 1.000 |

## Limitaciones

- Todos los datos son sintéticos
- Sin GPU: autoencoder en CPU
- Prototipo no probado en entorno industrial
- Fusión multimodal es demostración funcional

## Trabajo futuro

- Kafka/Spark para streaming
- MQTT para conectividad IoT
- PostgreSQL para escalabilidad
- Despliegue cloud
- Sensores físicos reales
