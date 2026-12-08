"""Post-training smoke test: verifies that every artifact exists and models load.

Usage: ``python scripts/smoke_test.py`` (exit code 1 on failure).
"""

import sys

from iot_anomaly.config import get_settings
from iot_anomaly.models.sensor import BaselineZScore, SensorAnomalyDetector
from iot_anomaly.models.thermal import ThermalAnomalyDetector

EXPECTED_FIGURES = [
    "sensor_confusion_matrix.png",
    "sensor_roc_pr_curves.png",
    "thermal_confusion_matrix.png",
    "thermal_roc_pr_curves.png",
]


def main() -> int:
    s = get_settings()
    checks: list[tuple[str, bool]] = []
    for path in (
        s.sensor_model_path,
        s.baseline_model_path,
        s.thermal_model_path,
        s.thermal_calibration_path,
        *(
            s.metrics_dir / f"{m}.json"
            for m in ("isolation_forest", "baseline_zscore", "thermal_autoencoder")
        ),
        *(s.figures_dir / f for f in EXPECTED_FIGURES),
    ):
        checks.append((f"exists: {path.relative_to(s.artifacts_dir.parent)}", path.exists()))

    for label, loader in (
        ("load sensor model", lambda: SensorAnomalyDetector().load(s.sensor_model_path)),
        ("load baseline model", lambda: BaselineZScore().load(s.baseline_model_path)),
        (
            "load thermal model",
            lambda: ThermalAnomalyDetector().load(s.thermal_model_path, s.thermal_calibration_path),
        ),
    ):
        try:
            loader()
            checks.append((label, True))
        except Exception as exc:
            checks.append((f"{label}: {exc}", False))

    for label, ok in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {label}")
    failed = sum(not ok for _, ok in checks)
    print(f"\n{len(checks) - failed}/{len(checks)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
