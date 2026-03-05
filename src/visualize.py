"""
Visualization Module for Model Evaluation Outputs.

Produces publication-quality plots for the confusion matrix,
feature importance ranking, and class distribution.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


# ---------------------------------------------------------------------------
# Style Configuration
# ---------------------------------------------------------------------------
plt.rcParams.update(
    {
        "figure.facecolor": "#0f1117",
        "axes.facecolor": "#161b22",
        "axes.edgecolor": "#30363d",
        "axes.labelcolor": "#c9d1d9",
        "text.color": "#c9d1d9",
        "xtick.color": "#8b949e",
        "ytick.color": "#8b949e",
        "grid.color": "#21262d",
        "font.family": "sans-serif",
        "font.size": 11,
    }
)

ACCENT = "#58a6ff"
ACCENT_ALT = "#f78166"
CMAP = sns.color_palette(["#161b22", "#1f6feb", "#58a6ff"], as_cmap=True)


def plot_confusion_matrix(cm, output_dir: str = "outputs") -> str:
    """Save confusion matrix heatmap and return the file path."""
    os.makedirs(output_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5.5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap=CMAP,
        linewidths=0.8,
        linecolor="#30363d",
        cbar_kws={"shrink": 0.75},
        annot_kws={"size": 16, "weight": "bold"},
        ax=ax,
    )
    ax.set_xlabel("Predicted Label", fontsize=13, labelpad=10)
    ax.set_ylabel("Actual Label", fontsize=13, labelpad=10)
    ax.set_title("Confusion Matrix — Random Forest Classifier", fontsize=14, pad=14)
    ax.set_xticklabels(["Not Resolved", "Resolved"], fontsize=11)
    ax.set_yticklabels(["Not Resolved", "Resolved"], fontsize=11, rotation=0)

    path = os.path.join(output_dir, "confusion_matrix.png")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_feature_importance(feature_importances: dict, output_dir: str = "outputs") -> str:
    """Save horizontal bar chart of feature importances and return the file path."""
    os.makedirs(output_dir, exist_ok=True)

    names = list(feature_importances.keys())
    values = list(feature_importances.values())

    # Sort ascending for horizontal bar (bottom → top = least → most important)
    sorted_idx = np.argsort(values)
    names = [names[i] for i in sorted_idx]
    values = [values[i] for i in sorted_idx]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(names, values, color=ACCENT, edgecolor="#30363d", height=0.55)

    # Annotate values
    for bar, val in zip(bars, values):
        ax.text(
            bar.get_width() + 0.005,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}",
            va="center",
            fontsize=10,
            color="#8b949e",
        )

    ax.set_xlabel("Importance (Gini)", fontsize=12, labelpad=10)
    ax.set_title("Feature Importance — Random Forest", fontsize=14, pad=14)
    ax.set_xlim(0, max(values) * 1.25)
    ax.grid(axis="x", linestyle="--", alpha=0.3)

    path = os.path.join(output_dir, "feature_importance.png")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_class_distribution(y, output_dir: str = "outputs") -> str:
    """Save target variable distribution pie chart."""
    os.makedirs(output_dir, exist_ok=True)

    counts = np.bincount(y)
    labels = ["Not Resolved (0)", "Resolved (1)"]
    colors = [ACCENT_ALT, ACCENT]
    explode = (0.03, 0.03)

    fig, ax = plt.subplots(figsize=(6, 5))
    wedges, texts, autotexts = ax.pie(
        counts,
        labels=labels,
        colors=colors,
        autopct="%1.1f%%",
        startangle=140,
        explode=explode,
        textprops={"fontsize": 12},
        wedgeprops={"edgecolor": "#30363d", "linewidth": 1.2},
    )
    for t in autotexts:
        t.set_fontsize(13)
        t.set_weight("bold")

    ax.set_title("Target Variable Distribution", fontsize=14, pad=14)

    path = os.path.join(output_dir, "class_distribution.png")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path
