# Detección de anomalías IoT — Sensores + Imágenes térmicas

🇬🇧 [English version](README.md) (documentación completa)

Sistema de detección de anomalías multimodal para equipos IoT industriales,
desarrollado como **Trabajo Fin de Máster** del Máster en Inteligencia
Artificial y Data Engineering.

## ¿Qué hace?

- **Sensores** (temperatura, vibración, presión, corriente, RPM): Isolation
  Forest y una línea base Z-Score.
- **Imágenes térmicas** (32×32): autoencoder convolucional que detecta
  anomalías por error de reconstrucción.
- **Fusión tardía** ponderada de ambos scores, con una explicación de la decisión.
- **API REST** (FastAPI), **dashboard** (Streamlit) e historial en SQLite.

Todos los modelos se entrenan solo con datos normales, y el umbral se calibra
en el percentil 99 de los datos normales de validación. Así, `score > 0.5`
significa anomalía y la tasa esperada de falsos positivos es de aproximadamente el 1 %.

## Resultados (conjunto de prueba)

| Modelo | Modalidad | Precisión | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Autoencoder convolucional | Térmica | 0.980 | 1.000 | **0.990** | 1.000 |
| Z-Score (línea base) | Sensores | 0.812 | 1.000 | **0.897** | 1.000 |
| Isolation Forest | Sensores | 0.846 | 0.423 | 0.564 | 0.970 |

Los datos son **sintéticos**. Las anomalías de sensores son desplazamientos en una
sola variable, por eso la línea base Z-Score supera al Isolation Forest. En el
[CHANGELOG](CHANGELOG.md) están las diferencias con la versión 1.0, que tenía un error en los umbrales.

## Ejecución rápida

```bash
docker compose up --build
# API: http://localhost:8000/docs   ·   Dashboard: http://localhost:8501
```

Sin Docker (Python 3.11+):

```bash
pip install -e ".[dashboard,dev]"
iot-anomaly-train
uvicorn iot_anomaly.api.main:app --reload
streamlit run dashboard/app.py
```

En Windows también se pueden usar los scripts `.bat` (`setup_project.bat`,
`train_models.bat`, `run_all.bat`).

## Documentación

- [Arquitectura](docs/architecture.md) · [API](docs/api.md) · [Model card](docs/model-card.md)
- Material académico original (borradores, manuales, guion de sustentación):
  [docs/academic/](docs/academic/)

## Licencia

[MIT](LICENSE) © Fabián Núñez
