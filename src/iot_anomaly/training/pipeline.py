import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)

from iot_anomaly.config import ensure_dirs
from iot_anomaly.logging_config import setup_logging
from iot_anomaly.training.sensor import train as train_sensor
from iot_anomaly.training.thermal import train as train_thermal

logger = logging.getLogger(__name__)

def main():
    ensure_dirs()
    logger.info("=== Training all models ===")
    train_sensor()
    train_thermal()
    logger.info("=== All training complete ===")

if __name__ == "__main__":
    main()
