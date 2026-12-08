# Capítulo de Resultados - Borrador

## 1. Configuración experimental

- Hardware: CPU Intel/AMD (sin GPU)
- Sistema operativo: Windows 11 (64-bit)
- Python 3.11.4
- Semilla aleatoria: 42
- Partición de datos: 60% entrenamiento, 20% validación, 20% prueba
- Datos de sensores: 5,500 registros (5% anomalías)
- Imágenes térmicas: 400/100/100/100 (train/val/test normal/test anomalía)

## 2. Resultados del baseline (Z-Score)

| Métrica | Valor |
|---------|-------|
| Accuracy | 0.948 |
| Precision | 0.477 |
| Recall | 1.000 |
| F1-Score | 0.646 |
| ROC-AUC | 1.000 |
| PR-AUC | 1.000 |
| Tasa falsos positivos | 0.054 |
| Latencia media | 0.02 ms |

El baseline Z-Score tiene recall perfecto (detecta todas las anomalías) pero
precisión baja (muchos falsos positivos). Su ROC-AUC perfecto indica buena
separabilidad teórica.

## 3. Resultados de Isolation Forest

| Métrica | Valor |
|---------|-------|
| Accuracy | 0.972 |
| Precision | 0.672 |
| Recall | 0.788 |
| F1-Score | 0.726 |
| ROC-AUC | 0.970 |
| PR-AUC | 0.771 |
| Tasa falsos positivos | 0.019 |
| Latencia media | 17.1 ms |

Isolation Forest supera al baseline en precisión (+0.195), F1 (+0.080) y accuracy
(+0.024), con menor tasa de falsos positivos (0.019 vs 0.054). El recall es
inferior (0.788 vs 1.000), lo que indica que algunas anomalías no son detectadas.

## 4. Resultados del autoencoder

| Métrica | Valor |
|---------|-------|
| Accuracy | 0.630 |
| Precision | 1.000 |
| Recall | 0.260 |
| F1-Score | 0.413 |
| ROC-AUC | 1.000 |
| PR-AUC | 1.000 |
| Error medio reconstrucción | 0.00136 |
| Umbral (percentil 95) | 0.000476 |
| Latencia media | 121.4 ms |

El autoencoder tiene precisión perfecta (sin falsos positivos) pero recall bajo
(26% de anomalías detectadas). El ROC-AUC perfecto indica que existe un umbral
donde la separación es buena. La latencia es mayor debido a la inferencia en CPU.

## 5. Comparación de modelos

| Modelo | Accuracy | Precision | Recall | F1 | ROC-AUC | Latencia |
|--------|----------|-----------|--------|-----|---------|----------|
| Baseline Z-Score | 0.948 | 0.477 | 1.000 | 0.646 | 1.000 | 0.02 ms |
| Isolation Forest | 0.972 | 0.672 | 0.788 | 0.726 | 0.970 | 17.1 ms |
| Autoencoder CNN | 0.630 | 1.000 | 0.260 | 0.413 | 1.000 | 121.4 ms |

Isolation Forest ofrece el mejor balance entre precisión y recall. El autoencoder
requiere ajuste adicional o arquitectura más compleja para mejorar su recall.
El baseline es computacionalmente eficiente pero con muchos falsos positivos.

## 6. Latencias

La latencia de la API se midió con 100 repeticiones:
- Sensor (IsolationForest): 17.1 ms promedio
- Térmico (Autoencoder): 121.4 ms promedio
- Baseline Z-Score: 0.02 ms promedio

## 7. Pruebas de software

31 pruebas unitarias y de integración superadas exitosamente:
- 6 pruebas de datos de sensores
- 3 pruebas de modelo de sensores
- 3 pruebas de modelo térmico
- 7 pruebas de fusión
- 3 pruebas de base de datos
- 9 pruebas de API (incluyendo TestClient)

## 8. Evidencias

- Modelos guardados en `artifacts/models/`
- Métricas en `artifacts/metrics/`
- Figuras en `artifacts/figures/`
- 14 figuras generadas (matrices de confusión, curvas ROC/PR, distribuciones,
  reconstrucciones, series temporales)

## 9. Discusión

Isolation Forest demuestra ser efectivo para la detección de anomalías en datos
numéricos de sensores sintéticos. El autoencoder convolucional muestra potencial
pero requiere optimización adicional. La fusión multimodal ofrece un marco
flexible para combinar fuentes de datos heterogéneas.

## 10. Limitaciones

- Datos sintéticos: las métricas reflejan detección sobre patrones conocidos
- Autoencoder en CPU: limita la complejidad del modelo
- Sin validación en entorno industrial real
- La fusión multimodal es demostración funcional, no implementación lista para producción
