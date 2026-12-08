"""End-to-end training pipeline.

Run with ``iot-anomaly-train`` or ``python -m iot_anomaly.training.pipeline``.
"""

from __future__ import annotations

import argparse
import logging
from typing import Any

from iot_anomaly.config import Settings, get_settings
from iot_anomaly.logging_config import setup_logging
from iot_anomaly.training.sensor import train_sensor_models
from iot_anomaly.training.thermal import train_thermal_model

logger = logging.getLogger(__name__)


def run_pipeline(
    settings: Settings,
    epochs: int = 15,
    n_sensor_samples: int = 5500,
    thermal_counts: dict[str, int] | None = None,
    make_figures: bool = True,
) -> dict[str, Any]:
    """Train every model and return all metrics."""
    logger.info("=== Training pipeline started ===")
    results: dict[str, Any] = train_sensor_models(
        settings, n_samples=n_sensor_samples, make_figures=make_figures
    )
    results["thermal_autoencoder"] = train_thermal_model(
        settings, epochs=epochs, counts=thermal_counts, make_figures=make_figures
    )
    logger.info("=== Training pipeline finished ===")
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the IoT anomaly detection models.")
    parser.add_argument("--epochs", type=int, default=15, help="Autoencoder epochs (default 15)")
    parser.add_argument("--no-figures", action="store_true", help="Skip figure generation")
    args = parser.parse_args(argv)

    settings = get_settings()
    setup_logging(settings.log_level, settings.logs_dir / "training.log")
    run_pipeline(settings, epochs=args.epochs, make_figures=not args.no_figures)


if __name__ == "__main__":
    main()
