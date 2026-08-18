import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import shutil
import logging
from src.config import FIGURES_DIR, METRICS_DIR, MODELS_DIR, REPORT_DIR, ensure_dirs

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

def export():
    ensure_dirs()
    report_figures = REPORT_DIR / "figures"
    report_metrics = REPORT_DIR / "metrics"
    report_figures.mkdir(exist_ok=True)
    report_metrics.mkdir(exist_ok=True)

    for f in FIGURES_DIR.glob("*.png"):
        shutil.copy2(f, report_figures / f.name)
    logger.info(f"Copied {len(list(FIGURES_DIR.glob('*.png')))} figures")

    for f in METRICS_DIR.glob("*"):
        if f.is_file():
            shutil.copy2(f, report_metrics / f.name)
    logger.info(f"Copied {len(list(METRICS_DIR.glob('*')))} metric files")

    import json
    tree = generate_tree(Path(__file__).resolve().parent.parent)
    with open(REPORT_DIR / "project_tree.txt", "w", encoding="utf-8") as f:
        f.write(tree)
    logger.info("Generated project_tree.txt")

    logger.info("Export complete")

def generate_tree(root, prefix=""):
    parts = []
    items = sorted(root.iterdir()) if root.is_dir() else []
    for i, item in enumerate(items):
        if item.name.startswith(".") or item.name == "__pycache__":
            continue
        is_last = i == len(items) - 1
        connector = "+-- " if is_last else "|-- "
        parts.append(prefix + connector + item.name + ("/" if item.is_dir() else ""))
        if item.is_dir():
            extension = "    " if is_last else "|   "
            parts.append(generate_tree(item, prefix + extension))
    return "\n".join(parts)

if __name__ == "__main__":
    export()
