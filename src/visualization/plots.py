"""Reusable visualization helpers consuming real experiment arrays only."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Sequence, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils.export import save_figure


def plot_training_curves(
    history_df: pd.DataFrame,
    output_dir: Union[str, Path],
    filename: str = "training_curves",
    dpi: int = 300,
    formats: Iterable[str] = ("png", "svg", "pdf"),
) -> Dict[str, Path]:
    """Plot genuine training/validation loss and ROC-AUC trajectories from a history DataFrame."""
    fig = plt.figure(figsize=(11, 4.2))
    ax0 = fig.add_subplot(1, 2, 1)
    ax1 = fig.add_subplot(1, 2, 2)
    epochs = history_df["epoch"]

    ax0.plot(epochs, history_df["train_loss"], label="Train Loss", marker="o", linewidth=1.8)
    ax0.plot(epochs, history_df["val_loss"], label="Val Loss", marker="s", linewidth=1.8)
    ax0.set_xlabel("Epoch")
    ax0.set_ylabel("Loss")
    ax0.set_title("Loss Convergence")
    ax0.legend()
    ax0.grid(alpha=0.3)

    if "val_roc_auc" in history_df.columns:
        ax1.plot(epochs, history_df["val_roc_auc"], label="Val ROC-AUC", marker="s", linewidth=1.8)
    if "train_roc_auc" in history_df.columns:
        ax1.plot(epochs, history_df["train_roc_auc"], label="Train ROC-AUC", marker="o", linewidth=1.8)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("ROC-AUC")
    ax1.set_title("Discrimination Trajectory")
    ax1.legend()
    ax1.grid(alpha=0.3)

    fig.tight_layout()
    return save_figure(fig, output_dir=output_dir, base_filename=filename, dpi=dpi, formats=formats)


def plot_reliability_diagram(
    bin_confidences: np.ndarray,
    bin_accuracies: np.ndarray,
    output_dir: Union[str, Path],
    filename: str = "reliability_diagram",
    dpi: int = 300,
    formats: Iterable[str] = ("png", "svg", "pdf"),
) -> Dict[str, Path]:
    """Plot empirical calibration reliability diagram from computed bin statistics."""
    fig, ax = plt.subplots(figsize=(5.5, 5.0))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect Calibration")
    ax.plot(bin_confidences, bin_accuracies, marker="o", linewidth=2.0, label="Model")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Empirical Positive Fraction")
    ax.set_title("Reliability Diagram")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return save_figure(fig, output_dir=output_dir, base_filename=filename, dpi=dpi, formats=formats)


def plot_modality_weights(
    weights_by_modality: Dict[str, float],
    output_dir: Union[str, Path],
    filename: str = "modality_contributions",
    dpi: int = 300,
    formats: Iterable[str] = ("png", "svg", "pdf"),
) -> Dict[str, Path]:
    """Plot observed modality importance weights extracted from model forward outputs."""
    names: Sequence[str] = list(weights_by_modality.keys())
    values: Sequence[float] = [weights_by_modality[k] for k in names]

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.bar(names, values, color="#2B6CB0", edgecolor="#1A365D")
    ax.set_ylabel("Mean Attention / Confidence Weight")
    ax.set_title("Observed Modality Contributions")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return save_figure(fig, output_dir=output_dir, base_filename=filename, dpi=dpi, formats=formats)
