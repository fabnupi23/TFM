# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/) and the project
uses [Semantic Versioning](https://semver.org/).

## [2.0.0] — 2026-12-07

Portfolio-grade refactor. **Metrics changed**: if you cite results from v1.0, read
"Model fixes" first.

### Model fixes (behaviour change)

| Model | v1.0 F1 | v2.0 F1 | v1.0 precision / recall | v2.0 precision / recall | ROC-AUC (both) |
|---|---|---|---|---|---|
| Thermal autoencoder | 0.519 | **0.990** | 1.000 / 0.350 | 0.980 / 1.000 | 1.000 |
| Z-score baseline | 0.646 | **0.897** | 0.477 / 1.000 | 0.812 / 1.000 | 1.000 |
| Isolation Forest | 0.471 | **0.564** | 0.316 / 0.923 | 0.846 / 0.423 | 0.970 |

*v1.0 values come from the `artifacts/metrics` files committed in v1.0. The README
of v1.0 reported different numbers (Isolation Forest F1 0.726, autoencoder 0.413) that
did not match those files.*

- **Critical:** the thermal autoencoder (and the z-score baseline) normalised each
  score by the **maximum of the current batch**. A single uploaded image therefore
  always scored `1.0`, and the API classified *every* thermal image as an anomaly.
  The calibrated threshold that training computed was never used.
- Isolation Forest also ignored its computed threshold and used a fixed cut-off on
  a min-max normalised score.
- **Fix:** a shared `ScoreCalibrator` maps raw scores through a logistic function
  centred on the p99 of *normal validation* scores. Scores are batch-independent,
  0.5 is always the decision threshold, and modalities are comparable for fusion.
  ROC-AUC (threshold-free) is unchanged, which confirms the models themselves were sound.
- The thermal dataset seed used `hash(subset)`, which Python randomises per
  process, so data and metrics changed between runs. Fixed seed offsets are now used,
  and two runs give identical metrics.
- The sensor scaler is fitted on normal training data only, and stored inside the
  model artifact.
- Reconstruction-example figure now shows normal **and** anomalous images (v1.0
  showed only the first five test images, all of them normal).
- New finding, now documented: with additive single-variable anomalies, the
  z-score baseline outperforms Isolation Forest.

### API

- `DELETE /predictions` requires `X-API-Key` (disabled when no key is configured)
  and returns the real number of deleted rows (v1.0 always returned 0).
- Uploads are validated: 415 for non-images, 413 when over the size limit, 400 when the file cannot be decoded.
- 500 responses no longer include exception messages.
- Typed response models for every endpoint. Inference runs in the thread pool.
- Response changes: thermal images moved to `images.{original,reconstruction,difference}_b64`.
  A fusion request now stores **one** history record (v1.0 stored three).
- Fusion explanation text is in English.

### Engineering

- Installable package `iot_anomaly` (src layout), with no `sys.path` manipulation.
- Typed settings via environment variables (`IOT_*`).
- Repository pattern for SQLite, with timezone-aware timestamps and a schema with CHECK constraints.
- Test suite rebuilt: 100+ tests with 99 % coverage, including regression tests
  for each bug above.
- Docker multi-stage image and `docker compose up` demo.
- GitHub Actions CI: ruff, mypy, pytest with a coverage gate, Docker build.
- pre-commit, Makefile, `.gitattributes`, MIT license.
- Generated data is no longer versioned. Academic drafts moved to `docs/academic/`.

## [1.0.0] — 2026-08-18

Initial academic prototype (tag `v1.0-academic-original`).
