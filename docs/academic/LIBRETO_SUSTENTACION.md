# Libreto de sustentación (15-20 minutos)

## Introducción (2 min)

"Buenos días/tardes. Mi nombre es [Nombre] y presento el Trabajo Fin de Máster
titulado 'Detección de anomalías IoT mediante técnicas de Machine Learning y
Data Engineering'. Este prototipo académico demuestra cómo combinar datos de
sensores numéricos e imágenes térmicas para detectar anomalías en equipos IoT."

*Mostrar: Diagrama de arquitectura (architecture_diagram.png)*

## Objetivo y alcance (2 min)

"El objetivo es construir un sistema funcional que:
1. Genere datos sintéticos controlados de sensores IoT
2. Detecte anomalías numéricas con Isolation Forest
3. Detecte anomalías térmicas con un autoencoder convolucional
4. Combine ambas fuentes mediante fusión tardía
5. Exponga los resultados via API REST y dashboard"

## Metodología (3 min)

"El proyecto se divide en cinco módulos principales..."

*Mostrar: project_tree.txt o estructura visual*

"Para los datos numéricos, generamos 5,500 registros con 5 variables y
aproximadamente 5% de anomalías. Para las imágenes térmicas, generamos
700 imágenes de 32x32 píxeles con tres tipos de anomalías."

## Modelo numérico (3 min)

"El modelo principal es Isolation Forest de scikit-learn, entrenado exclusivamente
con datos normales. Como baseline usamos un Z-Score multivariable."

*Mostrar: sensor_confusion_matrix.png y sensor_roc_pr_curves.png*

"Resultados del Isolation Forest:
- Accuracy: 97.2%
- Precisión: 67.2%
- Recall: 78.8%
- F1: 72.6%
- ROC-AUC: 0.970"

## Modelo térmico (3 min)

"Para las imágenes térmicas implementamos un autoencoder convolucional
con TensorFlow/Keras."

*Mostrar: thermal_reconstruction_examples.png y thermal_error_distribution.png*

"Resultados:
- Accuracy: 63%
- Precisión: 100% (sin falsos positivos)
- Recall: 26%
- ROC-AUC: 1.0 (buena separabilidad)"

## Fusión multimodal y API (2 min)

"La fusión tardía combina ambos scores con pesos configurables.
La API REST expone 9 endpoints con documentación Swagger."

*Mostrar: Swagger /docs en navegador*

## Demostración (4-5 min)

"Voy a realizar una demostración en vivo..."

1. Iniciar API
2. Health check
3. Predicción normal con sensores
4. Predicción anómala con sensores
5. Predicción con imagen térmica
6. Fusión multimodal
7. Dashboard - mostrar predicciones

## Conclusiones y trabajo futuro (2 min)

"Conclusiones:
1. Isolation Forest es efectivo para datos numéricos (F1: 0.726)
2. El autoencoder requiere optimización (F1: 0.413)
3. La fusión multimodal es viable y flexible

Trabajo futuro:
- Kafka/Spark para streaming
- Sensores físicos reales
- Arquitecturas más avanzadas (LSTM, Transformers)
- Despliegue cloud"

## Preguntas probables del jurado

**P: ¿Por qué usar datos sintéticos?**
R: Por disponibilidad y reproducibilidad. Los datos sintéticos permiten
controlar todas las variables y validar el funcionamiento del sistema antes
de trabajar con datos reales.

**P: ¿El autoencoder tiene bajo recall, cómo se mejoraría?**
R: Se podría mejorar con: arquitectura más profunda, más épocas de
entrenamiento, aumento de datos, o usar un umbral diferente. También
podríamos explorar VAEs o GANs.

**P: ¿Cómo se sincronizan las fuentes en la fusión?**
R: En este prototipo no hay sincronización real. Es una limitación documentada.
En un entorno industrial se necesitaría un bus de datos temporal como Kafka.

**P: ¿Se probó con datos reales?**
R: No. Es un prototipo académico. Todos los resultados son sobre datos sintéticos
controlados.

**P: ¿Por qué no usar GPU?**
R: Para mantener la accesibilidad del prototipo. Cualquier computador con
CPU puede ejecutar el sistema completo.
