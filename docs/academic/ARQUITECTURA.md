# Arquitectura del prototipo

## Diagrama

Ver `artifacts/figures/architecture_diagram.png`.

## Componentes

### 1. Generación de datos sintéticos
- **Sensores**: CSV con temperatura, vibración, presión, corriente y RPM.
  Aproximadamente 5% de anomalías etiquetadas.
- **Térmicas**: Imágenes PNG de 32x32 píxeles en escala de grises.
  400 normales de entrenamiento, 100 de validación, 200 de prueba (100 normales + 100 anómalas).

### 2. Pipeline de preprocesamiento
- Validación de columnas y tipos
- Tratamiento de valores faltantes (mediana)
- Estandarización con StandardScaler
- División train/val/test (60/20/20) respetando orden temporal

### 3. Modelo numérico
- **Principal**: IsolationForest (scikit-learn)
  - Entrenamiento solo con datos normales
  - Score normalizado entre 0 y 1
  - Umbral definido con validación
- **Baseline**: Z-Score multivariable
  - Media y desviación por variable
  - Score agregado como máximo z-score

### 4. Modelo térmico
- Autoencoder convolucional (TensorFlow/Keras)
- Arquitectura: Conv2D(16) → MaxPool → Conv2D(8) → MaxPool → Conv2D(8) → UpSample → Conv2D(8) → UpSample → Conv2D(16) → Conv2D(1)
- Entrenamiento solo con imágenes normales
- Error de reconstrucción (MSE) como métrica de anomalía

### 5. Fusión multimodal
- Fusión tardía con media ponderada
- Pesos configurables (por defecto 0.5 y 0.5)
- Explicación automática de contribución

### 6. API REST
- FastAPI con 9 endpoints
- Documentación Swagger en /docs
- Validación Pydantic
- Multipart para imágenes

### 7. Dashboard
- Streamlit con 7 pestañas
- Consumo de API via requests
- Diseño responsive

### 8. Persistencia
- SQLite con tabla de predicciones
- CRUD básico (insert, select, delete)

## Flujo de datos

```
Datos sensores CSV → Preprocesamiento → IsolationForest → Score numérico
                                                                  ↓
Imágenes térmicas PNG → Autoencoder → Error reconstrucción → Score térmico
                                                                  ↓
                                                          Fusión tardía → API → Dashboard
```

## Trabajo futuro (no implementado)
- Kafka/Spark para streaming
- MQTT para IoT
- PostgreSQL
- Autenticación
- Despliegue cloud
- Sensores físicos reales
