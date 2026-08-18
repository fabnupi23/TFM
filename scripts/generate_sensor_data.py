import logging
import sys
sys.path.insert(0, ".")
from src.config import ensure_dirs
from src.sensor_data import generate_sensor_data, save_sensor_data

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

def main():
    ensure_dirs()
    logger.info("Generating sensor data...")
    df = generate_sensor_data()
    save_sensor_data(df)
    logger.info(f"Generated {len(df)} records")
    logger.info(f"  Normal: {len(df[df['label']==0])}")
    logger.info(f"  Anomalies: {len(df[df['label']==1])}")

if __name__ == "__main__":
    main()
