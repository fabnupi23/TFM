# Capítulo de Desarrollo - Borrador

## 1. Requisitos funcionales y no funcionales

### Funcionales
- Generación reproducible de datos sintéticos IoT
- Detección de anomalías en datos numéricos de sensores
- Detección de anomalías en imágenes térmicas
- Fusión multimodal de ambas fuentes
- API REST para predicción
- Dashboard interactivo
- Persistencia de predicciones

### No funcionales
- Ejecución local en Windows 11 con Python 3.11
- Sin dependencia de GPU
- Reproducibilidad con semilla aleatoria fija (42)
- Separación de entrenamiento, validación y prueba
- Pruebas unitarias y de integración

## 2. Arquitectura implementada

El sistema sigue una arquitectura de microservicios simplificada con cinco capas:
(1) generación y preprocesamiento de datos, (2) modelos de machine learning,
(3) API REST, (4) dashboard, (5) persistencia. La comunicación entre capas
se realiza mediante archivos (datos procesados) y HTTP (API-dashboard).

## 3. Estructura del proyecto

Ver `artifacts/report/project_tree.txt` para el árbol completo.

## 4. Generación de datos sintéticos

### Sensores numéricos
Se generaron 5,500 registros con 5 variables (temperatura, vibración, presión,
corriente, RPM) y etiqueta de anomalía. Las series temporales incluyen tendencias
suaves, ciclos sinusoidales y ruido gaussiano. Se introdujeron aproximadamente
5% de anomalías (275 registros) de 6 tipos diferentes.

### Imágenes térmicas
Se generaron 700 imágenes de 32×32 píxeles en escala de grises (0-255):
400 normales de entrenamiento, 100 normales de validación, 100 normales de prueba
y 100 anómalas de prueba. Las anomalías incluyen puntos calientes, asimetrías
térmicas y regiones de sobrecalentamiento.

## 5. Pipeline numérico

El pipeline incluye: validación de columnas, tratamiento de valores faltantes
(mediana), estandarización con StandardScaler y división temporal 60/20/20.
Los datos procesados se persisten en formato numpy array para reproducibilidad.

## 6. Isolation Forest y baseline

### Isolation Forest
Modelo principal con 100 estimadores, entrenado exclusivamente con datos normales
del conjunto de entrenamiento (3,138 muestras). El umbral de anomalía se calculó
con el percentil 5 de los scores del entrenamiento normal. Los scores se normalizan
al rango [0, 1].

### Baseline Z-Score
Modelo de comparación que calcula el z-score máximo entre todas las variables.
El umbral se ajustó con el percentil 95 de los scores de validación.

## 7. Pipeline térmico

Las imágenes se cargan desde archivos PNG y se normalizan a [0, 1]. No se aplica
aumento de datos. Las particiones se mantienen separadas físicamente en directorios.

## 8. Autoencoder convolucional

Arquitectura: Conv2D(16,3) → MaxPool(2) → Conv2D(8,3) → MaxPool(2) →
Conv2D(8,3) → UpSample(2) → Conv2D(8,3) → UpSample(2) → Conv2D(16,3) →
Conv2D(1,3,sigmoid). Compilado con Adam y MSE. EarlyStopping con paciencia de 5
épocas y restore_best_weights. Máximo 15 épocas. Umbral: percentil 95 del error
de reconstrucción en validación normal.

## 9. Fusión multimodal

Fusión tardía: `global_score = sensor_weight * sensor_score + thermal_weight * thermal_score`.
Pesos por defecto 0.5 y 0.5. Umbral global 0.5. La función genera una explicación
automática indicando qué modalidad contribuyó más al resultado.

## 10. API

FastAPI con 9 endpoints, validación Pydantic, documentación Swagger automática.
Carga de modelos al iniciar. Multipart para imágenes. Códigos HTTP correctos.

## 11. Dashboard

Streamlit con 7 pestañas. Consume la API mediante requests HTTP. Manejo de
errores si la API no está disponible.

## 12. Persistencia

SQLite con tabla predictions. La tabla se crea automáticamente al iniciar la API.
Historial consultable y eliminable.

## 13. Pruebas

31 pruebas con pytest, incluyendo TestClient para la API. Cobertura de datos,
modelos, fusión, base de datos y API.

## 14. Consideraciones éticas y reproducibilidad

Todos los datos son sintéticos. Semilla aleatoria fija (42). Código disponible
para revisión. No se utilizan datos reales de pacientes, equipos o personas.
