# Limitaciones del prototipo

## 1. Datos sintéticos
Todos los datos utilizados en este prototipo son **datos sintéticos controlados**,
generados específicamente para fines académicos. No representan mediciones reales
de equipos industriales.

## 2. Fusión multimodal
Las imágenes térmicas y los datos de sensores se generan de forma independiente.
No existe sincronización temporal entre ambas fuentes. La fusión es una
demostración funcional del concepto, no una implementación lista para producción.

## 3. Sin GPU
El autoencoder convolucional se ejecuta en CPU. Esto limita:
- El tamaño de las imágenes (32x32)
- La complejidad de la arquitectura
- La velocidad de entrenamiento e inferencia

## 4. Sin despliegue industrial
El prototipo no ha sido probado en un entorno industrial real.
No se garantiza su funcionamiento con datos de sensores físicos.

## 5. Sin procesamiento en streaming
Los datos se procesan en lotes (batch). No hay soporte para Kafka, Spark
u otras tecnologías de streaming.

## 6. Cobertura del autoencoder
El autoencoder tiene una precisión del 63% y un recall del 26% en la detección
de anomalías térmicas. Esto se debe a:
- La simplicidad de la arquitectura
- La naturaleza sintética de los datos
- El entrenamiento exclusivo con imágenes normales

## 7. Sin autenticación
La API no implementa autenticación ni control de acceso.

## 8. Sin escalabilidad
SQLite es adecuado para prototipos pero no escala a múltiples usuarios
concurrentes o grandes volúmenes de datos.

## 9. Sin pruebas en tiempo real
No se ha evaluado la latencia en un entorno de producción con carga real.

## 10. Reproducibilidad
Aunque se fijan semillas aleatorias, pequeñas variaciones en el entorno
(hardware, versiones de librerías) pueden producir resultados ligeramente
diferentes.
