"""Generate the synthetic sensor dataset into ``data/raw/sensor_data.csv``."""

import logging

from iot_anomaly.config import get_settings
from iot_anomaly.data.sensor import generate_sensor_data, save_sensor_data
from iot_anomaly.logging_config import setup_logging

logger = logging.getLogger(__name__)


def main() -> None:
    settings = get_settings()
    setup_logging(settings.log_level)
    df = generate_sensor_data(seed=settings.random_seed)
    save_sensor_data(df, settings.raw_dir / "sensor_data.csv")
    logger.info("Generated %d records (%d anomalies)", len(df), int(df["label"].sum()))


if __name__ == "__main__":
    main()
