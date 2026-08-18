import logging
import sys
sys.path.insert(0, ".")
from src.config import ensure_dirs
from src.thermal_data import generate_thermal_dataset

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def main():
    ensure_dirs()
    logger.info("Generating thermal data...")
    generate_thermal_dataset()
    logger.info("Thermal images generated")

if __name__ == "__main__":
    main()
