# Model card — IoT anomaly detectors

## Intended use

Research and demonstration of multimodal, unsupervised anomaly detection for
rotating industrial equipment. **This model is not validated for safety-critical decisions or for real
equipment.**

## Data

All data is **synthetic** and generated deterministically (`IOT_RANDOM_SEED=42`).

**Telemetry** (`data/sensor.py`)
- 5,500 readings: 95 % normal and 5 % anomalous.
- Normal operation consists of correlated periodic signals plus Gaussian noise across five channels.
- Six failure modes: overheating (+15 °C), vibration (+2.5 mm/s), pressure leak (−8 kPa),
  electrical overload (+4 A), overspeed (+300 RPM), and a combined mode.
- Split sequentially 60 / 20 / 20. Models see **only normal rows** for fitting and calibration.

**Thermal images** (`data/thermal.py`)
- 32×32 grayscale images of a radially heated component.
- 400 normal training images, 100 normal validation images, and a test set of 100 normal and 100 anomalous images.
- Three anomaly types: localised hotspot, left/right asymmetry, and corner overheating.

## Models

| Model | Input | Raw anomaly score |
|---|---|---|
| Isolation Forest (100 trees) | standardised telemetry | `−score_samples(x)` |
| Z-score baseline | standardised telemetry | `max_i |z_i|` |
| Conv. autoencoder (16-8-8 filters, 8×8×8 bottleneck) | thermal image | reconstruction MSE |

## Score calibration

For each model, the raw scores of the **normal validation** samples define:

- `threshold` = 99th percentile, configurable with `IOT_THRESHOLD_PERCENTILE`.
- `scale` = standard deviation.

The served score is `sigmoid((raw − threshold) / scale)`. It equals 0.5 exactly at the
threshold, is monotonic, does not depend on the other samples in a request, and
implies a target false-positive rate of about 1 % on normal data.

## Evaluation (test set)

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC | FPR | Latency* |
|---|---|---|---|---|---|---|---|
| Conv. autoencoder | 0.980 | 1.000 | 0.990 | 1.000 | 1.000 | 2.0 % | ~30 ms |
| Z-score baseline | 0.812 | 1.000 | 0.897 | 1.000 | 1.000 | 1.1 % | <1 ms |
| Isolation Forest | 0.846 | 0.423 | 0.564 | 0.970 | 0.771 | 0.4 % | ~15 ms |

\*Single-sample latency on a laptop CPU, measured in-process (no HTTP).

Confusion matrices — autoencoder: TP 100, FP 2, TN 98, FN 0. Z-score: TP 52,
FP 12, TN 1036, FN 0. Isolation Forest: TP 22, FP 4, TN 1044, FN 30.

### Interpretation

- **The simple baseline wins on telemetry.** The synthetic failure modes are large
  additive shifts, mostly in a single channel, which is exactly what a max-|z| rule
  detects. Isolation Forest ranks the anomalies well (ROC-AUC 0.97), but at the
  p99 threshold it misses the mildest ones (recall 0.42). Lowering the percentile
  trades precision for recall.
- **Perfect AUCs reflect easy synthetic data**, not expected real-world performance.

## Limitations

1. **Synthetic data.** Real sensors show drift, missing values, seasonality and
   gradual degradation that are not modelled here.
2. **Fusion dilution.** With the default weights (0.5 / 0.5) and threshold (0.5),
   a strong anomaly in one modality combined with a very normal reading in the other
   lands near the threshold. A test documents this behaviour. Alternatives are
   max-rule fusion, a noisy-OR rule, or a learned meta-classifier.
3. **No temporal context.** Each reading is scored independently, so slowly developing
   faults are invisible until they cross the threshold.
4. **Modalities are not physically paired.** Thermal images and telemetry come
   from independent generators.
5. **Calibration assumes stationarity** of normal operation. In production, the
   threshold should be recalibrated and drift monitored.

## Ethical and operational considerations

- False negatives on real equipment could delay maintenance; false positives cost
  inspection time. The percentile threshold makes this trade-off explicit and configurable.
- Model artifacts are pickled. Load only artifacts produced by this pipeline.
