"""Figures for the training report (labels in Spanish: they are used in the thesis)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc, precision_recall_curve, roc_curve

from iot_anomaly.data.sensor import SENSOR_COLUMNS

logger = logging.getLogger(__name__)

plt.rcParams["figure.dpi"] = 120


def save_figure(fig: Any, out_dir: Path, name: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / name
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    logger.info("Saved figure to %s", path)
    return path


def plot_sensor_timeseries(out_dir: Path, df, name="sensor_timeseries.png"):
    fig, axes = plt.subplots(5, 1, figsize=(12, 10), sharex=True)
    cols = SENSOR_COLUMNS
    for ax, col in zip(axes, cols, strict=True):
        colors = df["label"].map({0: "blue", 1: "red"})
        ax.scatter(range(len(df)), df[col], c=colors, s=2, alpha=0.6)
        ax.set_ylabel(col)
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Muestra")
    fig.suptitle("Series temporales de sensores (azul=normal, rojo=anomalía)")
    return save_figure(fig, out_dir, name)


def plot_confusion_matrix(
    out_dir: Path, cm, class_names, name="confusion_matrix.png", title="Matriz de confusión"
):
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.set_title(title)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    ax.set_ylabel("Real")
    ax.set_xlabel("Predicción")
    return save_figure(fig, out_dir, name)


def plot_score_distribution(
    out_dir: Path, scores_normal, scores_anomaly, name="score_distribution.png"
):
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.linspace(0, 1, 41).tolist()
    ax.hist(scores_normal, bins=bins, alpha=0.6, label="Normal", color="blue")
    ax.hist(scores_anomaly, bins=bins, alpha=0.6, label="Anomalía", color="red")
    ax.axvline(0.5, color="green", linestyle="--", label="Umbral calibrado (0.5)")
    ax.set_xlabel("Score calibrado")
    ax.set_ylabel("Frecuencia")
    ax.set_title("Distribución de scores")
    ax.legend()
    ax.grid(True, alpha=0.3)
    return save_figure(fig, out_dir, name)


def plot_anomalies_over_time(out_dir: Path, y_true, scores, name="anomalies_over_time.png"):
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.plot(scores, color="black", alpha=0.7, linewidth=0.5)
    anomaly_idx = np.where(y_true == 1)[0]
    ax.scatter(anomaly_idx, scores[anomaly_idx], color="red", s=10, label="Anomalía real")
    ax.set_xlabel("Muestra")
    ax.set_ylabel("Score")
    ax.set_title("Anomalías en el tiempo")
    ax.legend()
    ax.grid(True, alpha=0.3)
    return save_figure(fig, out_dir, name)


def plot_comparison_variables(out_dir: Path, X_test, y_test, name="comparison_variables.png"):
    X_orig = X_test
    cols = SENSOR_COLUMNS
    fig, axes = plt.subplots(2, 3, figsize=(12, 6))
    axes = axes.flatten()
    for i, col in enumerate(cols):
        normal_vals = X_orig[y_test == 0, i]
        anomaly_vals = X_orig[y_test == 1, i]
        axes[i].boxplot([normal_vals, anomaly_vals])
        axes[i].set_xticklabels(["Normal", "Anomalía"])
        axes[i].set_ylabel(col)
        axes[i].grid(True, alpha=0.3)
    axes[-1].axis("off")
    fig.suptitle("Comparación de variables: normal vs anomalía")
    return save_figure(fig, out_dir, name)


def plot_roc_pr_curves(out_dir: Path, y_true, scores, name="roc_pr_curves.png"):
    fpr, tpr, _ = roc_curve(y_true, scores)
    precision, recall, _ = precision_recall_curve(y_true, scores)
    roc_auc = auc(fpr, tpr)
    pr_auc = auc(recall, precision)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(fpr, tpr, label=f"ROC (AUC={roc_auc:.3f})")
    ax1.plot([0, 1], [0, 1], "k--")
    ax1.set_xlabel("FPR")
    ax1.set_ylabel("TPR")
    ax1.set_title("Curva ROC")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(recall, precision, label=f"PR (AUC={pr_auc:.3f})")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precisión")
    ax2.set_title("Curva Precisión-Recall")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    return save_figure(fig, out_dir, name)


def plot_training_history(out_dir: Path, history, name="training_history.png"):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(history.history["loss"], label="Entrenamiento")
    ax.plot(history.history["val_loss"], label="Validación")
    ax.set_xlabel("Época")
    ax.set_ylabel("MSE")
    ax.set_title("Pérdida del autoencoder")
    ax.legend()
    ax.grid(True, alpha=0.3)
    return save_figure(fig, out_dir, name)


def plot_error_distribution(
    out_dir: Path, errors_normal, errors_anomaly, threshold, name="error_distribution.png"
):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(errors_normal, bins=30, alpha=0.6, label="Normal", color="blue")
    ax.hist(errors_anomaly, bins=30, alpha=0.6, label="Anomalía", color="red")
    ax.axvline(threshold, color="green", linestyle="--", label=f"Umbral={threshold:.4f}")
    ax.set_xlabel("Error de reconstrucción (MSE)")
    ax.set_ylabel("Frecuencia")
    ax.set_title("Distribución de errores de reconstrucción")
    ax.legend()
    ax.grid(True, alpha=0.3)
    return save_figure(fig, out_dir, name)


def plot_reconstruction_examples(
    out_dir: Path, X_original, X_reconstructed, y_true, n=5, name="reconstruction_examples.png"
):
    fig, axes = plt.subplots(3, n, figsize=(2 * n, 6))
    for i in range(n):
        axes[0, i].imshow(X_original[i].squeeze(), cmap="hot", vmin=0, vmax=1)
        axes[0, i].set_title(f"Original {'A' if y_true[i] else 'N'}")
        axes[0, i].axis("off")
        axes[1, i].imshow(X_reconstructed[i].squeeze(), cmap="hot", vmin=0, vmax=1)
        axes[1, i].set_title("Reconstruida")
        axes[1, i].axis("off")
        diff = np.abs(X_original[i] - X_reconstructed[i]).squeeze()
        axes[2, i].imshow(diff, cmap="hot", vmin=0, vmax=1)
        axes[2, i].set_title(f"Error={diff.mean():.4f}")
        axes[2, i].axis("off")
    fig.suptitle("Reconstrucción térmica: original, reconstruida y error")
    return save_figure(fig, out_dir, name)


def plot_sensor_comparison_histogram(out_dir: Path, X_test, y_test, name="sensor_histograms.png"):
    X_orig = X_test
    cols = SENSOR_COLUMNS
    fig, axes = plt.subplots(2, 3, figsize=(12, 6))
    axes = axes.flatten()
    for i, col in enumerate(cols):
        normal_vals = X_orig[y_test == 0, i]
        anomaly_vals = X_orig[y_test == 1, i]
        axes[i].hist(normal_vals, bins=30, alpha=0.6, label="Normal", color="blue")
        axes[i].hist(anomaly_vals, bins=30, alpha=0.6, label="Anomalía", color="red")
        axes[i].set_xlabel(col)
        axes[i].set_ylabel("Frecuencia")
        axes[i].legend()
        axes[i].grid(True, alpha=0.3)
    axes[-1].axis("off")
    fig.suptitle("Distribución de variables: normal vs anomalía")
    return save_figure(fig, out_dir, name)
