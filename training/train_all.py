import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)

from src.config import ensure_dirs
from src.logging_config import setup_logging
from training.train_sensor import train as train_sensor
from training.train_thermal import train as train_thermal

logger = logging.getLogger(__name__)

def main():
    ensure_dirs()
    logger.info("=== Training all models ===")
    train_sensor()
    train_thermal()
    logger.info("=== All training complete ===")

if __name__ == "__main__":
    main()
