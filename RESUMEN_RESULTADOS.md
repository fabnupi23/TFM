# Resumen de resultados

## Modelos entrenados

### Isolation Forest (modelo principal)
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

### Baseline Z-Score (comparación)
| Métrica | Valor |
|---------|-------|
| Accuracy | 0.948 |
| Precision | 0.477 |
| Recall | 1.000 |
| F1-Score | 0.646 |
| Tasa falsos positivos | 0.054 |
| Latencia media | 0.02 ms |

### Autoencoder CNN (térmico)
| Métrica | Valor |
|---------|-------|
| Accuracy | 0.630 |
| Precision | 1.000 |
| Recall | 0.260 |
| F1-Score | 0.413 |
| ROC-AUC | 1.000 |
| Error medio reconstrucción | 0.00136 |
| Latencia media | 121.4 ms |

## Datos generados
- 5,500 registros de sensores (5% anomalías)
- 700 imágenes térmicas 32x32

## Pruebas
- 31/31 pruebas unitarias superadas
- 30/30 smoke tests superados

## Artefactos
- 4 modelos guardados
- 5 conjuntos de métricas (JSON + CSV)
- 14 figuras generadas (PNG)
- Base de datos SQLite operativa
- API REST documentada en /docs
- Dashboard con 7 pestañas
