"""Generate the synthetic thermal image dataset into ``data/thermal/``."""

import logging

from iot_anomaly.config import get_settings
from iot_anomaly.data.thermal import generate_thermal_dataset
from iot_anomaly.logging_config import setup_logging

logger = logging.getLogger(__name__)


def main() -> None:
    settings = get_settings()
    setup_logging(settings.log_level)
    generate_thermal_dataset(settings.thermal_dir, seed=settings.random_seed)
    logger.info("Thermal images generated in %s", settings.thermal_dir)


if __name__ == "__main__":
    main()
