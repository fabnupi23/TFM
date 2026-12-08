# Manual de usuario - TFM IoT MVP

## Requisitos

- Windows 10/11
- Python 3.11 (64-bit)
- Conexión a Internet (solo para instalación inicial)

## Instalación

1. Abre una terminal (CMD) en la carpeta del proyecto.
2. Ejecuta: `setup_project.bat`

Este comando crea el entorno virtual e instala todas las dependencias.

## Uso básico

### 1. Generar datos sintéticos

```batch
generate_data.bat
```

### 2. Entrenar modelos

```batch
train_models.bat
```

### 3. Iniciar la API

```batch
run_api.bat
```

La API estará disponible en http://127.0.0.1:8000
Documentación Swagger: http://127.0.0.1:8000/docs

### 4. Iniciar el dashboard

En otra terminal:
```batch
run_dashboard.bat
```

El dashboard estará disponible en http://127.0.0.1:8501

### 5. Inicio rápido

```batch
run_all.bat
```

## Dashboard - Pestañas

### Inicio
Muestra el estado de la API y los modelos cargados.

### Sensores
Predicción con datos de sensores. Puedes:
- Introducir valores manualmente
- Usar ejemplos predefinidos (normal/anómalo)
- Cargar un archivo CSV
- Visualizar series temporales

### Imagen térmica
Predicción con imágenes térmicas. Puedes:
- Cargar una imagen PNG/JPG
- Ver ejemplos del dataset
- Ver original, reconstrucción y diferencia

### Fusión multimodal
Combina predicciones de sensores e imagen térmica.
Configura los pesos de cada modalidad.
Los pesos deben sumar 1.

### Métricas
Muestra las métricas de los modelos entrenados.
Incluye las figuras generadas.

### Historial
Consulta el historial de predicciones almacenadas en SQLite.
Puedes eliminar el historial completo.

### Arquitectura y limitaciones
Diagrama de arquitectura y lista de limitaciones.

## API - Endpoints

- `GET /` - Información de la API
- `GET /health` - Estado de salud
- `GET /model-info` - Información de modelos
- `GET /metrics` - Métricas de rendimiento
- `GET /predictions` - Historial de predicciones
- `DELETE /predictions` - Eliminar historial
- `POST /predict/sensor` - Predecir con sensores
- `POST /predict/thermal` - Predecir con imagen térmica
- `POST /predict/fusion` - Fusión multimodal

## Pruebas

```batch
run_tests.bat
```

## Verificación completa

```batch
verify_project.bat
```
