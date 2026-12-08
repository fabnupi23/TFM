import logging
import sys
from iot_anomaly.config import LOGS_DIR, ensure_dirs

def setup_logging(name="tfm_iot", level=logging.INFO):
    ensure_dirs()
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    fh = logging.FileHandler(LOGS_DIR / "tfm_iot.log", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger
