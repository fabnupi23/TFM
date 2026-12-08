import json
import pandas as pd
from iot_anomaly.config import METRICS_DIR, ensure_dirs
import logging

logger = logging.getLogger(__name__)

def save_metrics(name, metrics_dict):
    ensure_dirs()
    path = METRICS_DIR / f"{name}.json"
    with open(path, "w") as f:
        json.dump(metrics_dict, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved metrics to {path}")

    csv_path = METRICS_DIR / f"{name}.csv"
    flat = {}
    for k, v in metrics_dict.items():
        if isinstance(v, (list, dict)):
            flat[k] = str(v)
        else:
            flat[k] = v
    pd.DataFrame([flat]).to_csv(csv_path, index=False)
    logger.info(f"Saved metrics CSV to {csv_path}")

def load_metrics(name):
    path = METRICS_DIR / f"{name}.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)
