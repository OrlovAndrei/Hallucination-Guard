"""Plotting helpers shared by the evaluation script."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import StandardScaler


def make_plots(
    y_true: np.ndarray,
    metrics: pl.DataFrame,
    predictions: dict[str, dict[str, np.ndarray]],
    figure_dir: Path,
    metric_suffix: str = "oof",
    split_label: str = "out-of-fold",
    score_prefix: str = "OOF",
) -> None:
    figure_dir.mkdir(parents=True, exist_ok=True)
    two_classes = len(np.unique(y_true)) == 2

    if two_classes:
        fig, ax = plt.subplots(figsize=(8, 6))
        for name, values in predictions.items():
            fpr, tpr, _ = roc_curve(y_true, values["scores"])
            auc = roc_auc_score(y_true, values["scores"])
            ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
        ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Chance")
        ax.set(xlabel="False positive rate", ylabel="True positive rate", title=f"ROC curves ({split_label})")
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(figure_dir / "roc_curves.png", dpi=160)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8, 6))
        for name, values in predictions.items():
            precision, recall, _ = precision_recall_curve(y_true, values["scores"])
            ap = average_precision_score(y_true, values["scores"])
            ax.plot(recall, precision, label=f"{name} (AP={ap:.3f})")
        ax.axhline(float(np.mean(y_true)), color="k", linestyle="--", linewidth=1, label="Positive prevalence")
        ax.set(xlabel="Recall", ylabel="Precision", title=f"Precision-recall curves ({split_label})")
        ax.legend(loc="best", fontsize=8)
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(figure_dir / "precision_recall_curves.png", dpi=160)
        plt.close(fig)
    else:
        print(f"[{split_label}] skipping ROC/PR plots: a single class is present", flush=True)

    ordered = metrics.sort(f"f1_{metric_suffix}").to_dicts()
    names = [row["model"] for row in ordered]
    positions = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(13, max(5, 0.55 * len(ordered))))
    axes[0].barh(positions, [row[f"f1_{metric_suffix}"] for row in ordered], color="#4472C4")
    axes[0].set(yticks=positions, yticklabels=names, xlabel=f"{score_prefix} F1", ylabel="", title="F1 by model")
    axes[1].barh(positions, [row[f"roc_auc_{metric_suffix}"] for row in ordered], color="#ED7D31")
    axes[1].set(yticks=positions, yticklabels=names, xlabel=f"{score_prefix} ROC-AUC", ylabel="", title="ROC-AUC by model", xlim=(0, 1))
    for ax in axes:
        ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(figure_dir / "model_comparison.png", dpi=160)
    plt.close(fig)

    best_name = metrics.sort([f"f1_{metric_suffix}", f"roc_auc_{metric_suffix}"], descending=[True, True])[0, "model"]
    cm = confusion_matrix(y_true, predictions[best_name]["labels"], labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay(cm, display_labels=["No hallucination", "Hallucination"]).plot(
        ax=ax, cmap="Blues", colorbar=False, values_format="d"
    )
    ax.set_title(f"Best {score_prefix} F1 model: {best_name}")
    fig.tight_layout()
    fig.savefig(figure_dir / "best_confusion_matrix.png", dpi=160)
    plt.close(fig)


def make_embedding_plot(
    feature_frame: pl.DataFrame,
    feature_columns: list[str],
    output_path: Path,
    title: str = "PCA/t-SNE of the decider outputs",
) -> None:
    """Plot the feature vectors in 2D using PCA and t-SNE."""
    x = feature_frame.select(feature_columns).to_numpy().astype(float)
    y = feature_frame["label"].to_numpy().astype(int)
    if len(x) < 3:
        raise ValueError("At least three examples are required for a 2D embedding")

    x_scaled = StandardScaler().fit_transform(x)
    pca_coordinates = PCA(n_components=2).fit_transform(x_scaled)
    perplexity = min(8.0, (len(x) - 1) / 3.0)
    tsne_coordinates = TSNE(
        n_components=2,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
        max_iter=1000,
        random_state=42,
    ).fit_transform(x_scaled)

    class_styles = {
        0: {"color": "#2563EB", "label": "0 - no hallucination"},
        1: {"color": "#DC2626", "label": "1 - hallucination"},
    }
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    panels = (
        (axes[0], pca_coordinates, "PCA"),
        (axes[1], tsne_coordinates, f"t-SNE (perplexity={perplexity:g})"),
    )
    for ax, coordinates, panel_title in panels:
        for label, style in class_styles.items():
            mask = y == label
            ax.scatter(
                coordinates[mask, 0], coordinates[mask, 1],
                color=style["color"], label=style["label"], s=58, alpha=0.85,
                edgecolors="white", linewidths=0.6,
            )
        ax.set_title(panel_title)
        ax.set_xlabel("Component 1")
        ax.set_ylabel("Component 2")
        ax.grid(alpha=0.2)
        ax.legend(loc="best", fontsize=9)

    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
