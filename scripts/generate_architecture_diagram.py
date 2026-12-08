import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

from iot_anomaly.config import get_settings


def generate():
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 10)
    ax.axis("off")

    colors = {
        "data": "#4CAF50",
        "model": "#2196F3",
        "api": "#FF9800",
        "viz": "#9C27B0",
        "db": "#607D8B",
        "test": "#795548",
    }

    def draw_box(x, y, w, h, color, text, subtext=None):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.1", facecolor=color, edgecolor="black", alpha=0.85
        )
        ax.add_patch(rect)
        ax.text(
            x + w / 2,
            y + h / 2 + 0.1,
            text,
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
            color="white",
        )
        if subtext:
            ax.text(
                x + w / 2,
                y + h / 2 - 0.3,
                subtext,
                ha="center",
                va="center",
                fontsize=7,
                color="white",
                alpha=0.9,
            )

    def draw_arrow(x1, y1, x2, y2):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.5, color="gray")
        )

    draw_box(
        0.5,
        8,
        3,
        1.5,
        colors["data"],
        "Generación de Datos",
        "Sensores sintéticos (CSV)\nImágenes térmicas (PNG)",
    )
    draw_box(
        4.5,
        8,
        3,
        1.5,
        colors["data"],
        "Preprocesamiento",
        "Estandarización\nDivisión train/val/test",
    )
    draw_box(
        8.5, 8, 3, 1.5, colors["model"], "Modelo Numérico", "IsolationForest\n+ Baseline Z-Score"
    )
    draw_box(8.5, 5.5, 3, 1.5, colors["model"], "Modelo Térmico", "Autoencoder CNN\n32x32 píxeles")
    draw_box(
        4.5,
        5.5,
        3,
        1.5,
        colors["model"],
        "Fusión Tardía",
        "sensor_weight * sensor_score\n+ thermal_weight * thermal_score",
    )
    draw_box(0.5, 5.5, 3, 1.5, colors["db"], "Persistencia", "SQLite\npredictions.db")
    draw_box(0.5, 3, 3, 1.5, colors["api"], "API REST", "FastAPI\n/docs (Swagger)")
    draw_box(4.5, 3, 3, 1.5, colors["viz"], "Dashboard", "Streamlit\n7 pestañas")
    draw_box(8.5, 3, 3, 1.5, colors["test"], "Pruebas", "Pytest\nTestClient")
    draw_box(
        0.5,
        0.5,
        11,
        1.5,
        colors["api"],
        "Exportación de Resultados",
        "Métricas JSON/CSV · Figuras PNG · Reportes MD",
    )

    draw_arrow(3.5, 8.75, 4.5, 8.75)
    draw_arrow(7.5, 8.75, 8.5, 8.75)
    draw_arrow(10, 8, 10, 7)
    draw_arrow(8.5, 6.5, 7.5, 6.5)
    draw_arrow(4.5, 6.5, 3.5, 6.5)
    draw_arrow(3.5, 5.5, 3.5, 4.5)
    draw_arrow(4.5, 4.5, 4.5, 3)
    draw_arrow(10, 5.5, 10, 3)
    draw_arrow(3.5, 3, 3.5, 1.5)

    ax.set_title("Arquitectura del Prototipo - TFM IoT", fontsize=14, fontweight="bold")
    path = get_settings().figures_dir / "architecture_diagram.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Architecture diagram saved to {path}")


if __name__ == "__main__":
    generate()
