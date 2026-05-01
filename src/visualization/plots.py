"""
src/visualization/plots.py

All publication-ready matplotlib figures as standalone functions.
Each function saves to disk if save_path is provided and also
returns the figure object for inline display in notebooks.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from typing import Dict, List, Optional


PURPLE = "#534AB7"
AMBER  = "#BA7517"
TEAL   = "#0F6E56"
GRAY   = "#888780"
LIGHT  = "#F8F8F6"

METHOD_COLORS = {
    "doptimal":    PURPLE,
    "random":      AMBER,
    "uncertainty": TEAL,
}
METHOD_LABELS = {
    "doptimal":    "D-optimal",
    "random":      "Random sampling",
    "uncertainty": "Uncertainty sampling",
}


def _save(fig, path: Optional[str], dpi: int = 150) -> None:
    if path:
        fig.savefig(path, dpi=dpi, bbox_inches="tight")


def plot_class_distribution(
    y: np.ndarray,
    class_names: List[str],
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Bar chart of document counts per newsgroup class."""
    fig, ax = plt.subplots(figsize=(12, 5))
    counts  = [(y == i).sum() for i in range(len(class_names))]
    colors  = plt.cm.tab20(np.linspace(0, 1, len(class_names)))
    bars    = ax.barh(class_names, counts, color=colors, edgecolor="white", lw=0.5)
    ax.set_xlabel("Number of documents", fontsize=10)
    ax.set_title("Class distribution in training pool", fontsize=11, fontweight="500")
    ax.spines[["top", "right"]].set_visible(False)
    for bar, count in zip(bars, counts):
        ax.text(bar.get_width() + 3, bar.get_y() + bar.get_height() / 2,
                str(count), va="center", fontsize=8)
    plt.tight_layout()
    _save(fig, save_path)
    return fig


def plot_pca_variance(
    explained_variance_ratio: np.ndarray,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Cumulative and per-component explained variance."""
    cumulative = np.cumsum(explained_variance_ratio)
    n = len(explained_variance_ratio)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    ax = axes[0]
    ax.plot(range(1, n + 1), cumulative * 100, color=PURPLE, lw=2, marker="o", ms=3)
    ax.axhline(90, color=AMBER, lw=1, ls=":", label="90% threshold")
    ax.fill_between(range(1, n + 1), cumulative * 100, alpha=0.1, color=PURPLE)
    ax.set_xlabel("Number of components", fontsize=10)
    ax.set_ylabel("Cumulative explained variance (%)", fontsize=10)
    ax.set_title("PCA: cumulative explained variance", fontsize=11, fontweight="500")
    ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    ax.bar(range(1, min(21, n + 1)), explained_variance_ratio[:20] * 100,
           color=PURPLE, alpha=0.8, edgecolor="white")
    ax.set_xlabel("Principal component", fontsize=10)
    ax.set_ylabel("Explained variance (%)", fontsize=10)
    ax.set_title("PCA: variance per component (top 20)", fontsize=11, fontweight="500")
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    _save(fig, save_path)
    return fig


def plot_leverage_scores(
    scores: np.ndarray,
    w_opt: np.ndarray,
    d: int,
    support_thresh: float = 1e-4,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """KKT certificate: leverage score histogram and scatter."""
    is_selected = w_opt > support_thresh
    fig, axes   = plt.subplots(1, 2, figsize=(13, 4))

    ax = axes[0]
    ax.hist(scores[~is_selected], bins=60, color=GRAY, alpha=0.6,
            label=f"Unselected ({(~is_selected).sum():,})", density=True)
    ax.hist(scores[is_selected],  bins=20, color=PURPLE, alpha=0.9,
            label=f"Selected ({is_selected.sum()})", density=True)
    ax.axvline(d, color=AMBER, lw=1.5, ls=":", label=f"d = {d}")
    ax.set_xlabel(r"Leverage score $d_i(\mathbf{w}^*)$", fontsize=10)
    ax.set_ylabel("Density", fontsize=10)
    ax.set_title("KKT certificate: leverage score distribution", fontsize=11, fontweight="500")
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)

    ax = axes[1]
    ax.scatter(np.where(~is_selected)[0], scores[~is_selected],
               c=GRAY, s=2, alpha=0.3, label="Unselected")
    ax.scatter(np.where(is_selected)[0],  scores[is_selected],
               c=PURPLE, s=20, alpha=0.9, label="Selected")
    ax.axhline(d, color=AMBER, lw=1.5, ls=":", label=f"d = {d}")
    ax.set_xlabel("Document index", fontsize=10)
    ax.set_ylabel("Leverage score", fontsize=10)
    ax.set_title("Leverage scores across all documents", fontsize=11, fontweight="500")
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    _save(fig, save_path)
    return fig


def plot_performance_vs_budget(
    results: Dict,
    k_values: List[int],
    metric: str = "accuracy",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Line plot of mean +/- std performance vs labeling budget k."""
    fig, ax = plt.subplots(figsize=(9, 5))
    scale   = 100 if metric == "accuracy" else 1
    ylabel  = "Accuracy (%)" if metric == "accuracy" else "Macro F1"

    for name in results[k_values[0]]:
        color = METHOD_COLORS.get(name, GRAY)
        label = METHOD_LABELS.get(name, name)
        means, stds = [], []
        for k in k_values:
            vals = [t[metric] * scale for t in results[k][name]]
            means.append(np.mean(vals))
            stds.append(np.std(vals))
        means, stds = np.array(means), np.array(stds)
        ax.plot(k_values, means, color=color, lw=2, marker="o", ms=6, label=label)
        ax.fill_between(k_values, means - stds, means + stds, color=color, alpha=0.12)

    ax.set_xlabel("Labeling budget $k$", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(f"{ylabel} vs labeling budget", fontsize=12, fontweight="500")
    ax.legend(fontsize=9)
    ax.set_xticks(k_values)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    _save(fig, save_path)
    return fig


def plot_boxplots(
    results: Dict,
    k_values: List[int],
    metric: str = "accuracy",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Box plots of metric distribution across trials at each budget."""
    fig, ax = plt.subplots(figsize=(12, 5))
    scale   = 100 if metric == "accuracy" else 1
    ylabel  = "Accuracy (%)" if metric == "accuracy" else "Macro F1"
    method_names = list(results[k_values[0]].keys())
    positions    = np.arange(len(k_values))
    width        = 0.25

    for j, name in enumerate(method_names):
        color = METHOD_COLORS.get(name, GRAY)
        label = METHOD_LABELS.get(name, name)
        data  = [[t[metric] * scale for t in results[k][name]] for k in k_values]
        bp = ax.boxplot(
            data,
            positions=positions + (j - 1) * width,
            widths=width * 0.85,
            patch_artist=True,
            medianprops=dict(color="white", lw=2),
            whiskerprops=dict(color=GRAY, lw=1),
            capprops=dict(color=GRAY, lw=1),
            flierprops=dict(marker="o", ms=2, mfc=GRAY, alpha=0.4),
            boxprops=dict(facecolor=color, alpha=0.8),
        )
        ax.plot([], [], color=color, lw=4, alpha=0.8, label=label)

    ax.set_xlabel("Labeling budget $k$", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_title(f"{ylabel} distribution across trials", fontsize=12, fontweight="500")
    ax.set_xticks(positions)
    ax.set_xticklabels([f"k={k}" for k in k_values])
    ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    _save(fig, save_path)
    return fig


def plot_per_class_f1(
    per_class_f1s: Dict[str, np.ndarray],
    class_names: List[str],
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Grouped bar chart of per-class F1 for each method."""
    n_classes = len(class_names)
    x         = np.arange(n_classes)
    width     = 0.26
    fig, ax   = plt.subplots(figsize=(14, 5))

    for j, (name, f1_vals) in enumerate(per_class_f1s.items()):
        color = METHOD_COLORS.get(name, GRAY)
        label = METHOD_LABELS.get(name, name)
        ax.bar(x + (j - 1) * width, f1_vals, width, color=color, alpha=0.85, label=label)

    ax.set_xlabel("Newsgroup class", fontsize=10)
    ax.set_ylabel("F1 score", fontsize=10)
    ax.set_title("Per-class F1 score comparison", fontsize=11, fontweight="500")
    ax.set_xticks(x)
    ax.set_xticklabels([c.split(".")[-1] for c in class_names],
                       rotation=45, ha="right", fontsize=8)
    ax.legend(fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    _save(fig, save_path)
    return fig


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    title: str = "Confusion matrix (row-normalised)",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Row-normalised confusion matrix heatmap."""
    from sklearn.metrics import confusion_matrix
    cm      = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    short   = [c.split(".")[-1] for c in class_names]

    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(cm_norm, annot=False, cmap="Purples",
                xticklabels=short, yticklabels=short,
                linewidths=0.3, linecolor="white", ax=ax, vmin=0, vmax=1)
    ax.set_xlabel("Predicted class", fontsize=10)
    ax.set_ylabel("True class", fontsize=10)
    ax.set_title(title, fontsize=11, fontweight="500")
    plt.xticks(rotation=45, ha="right", fontsize=7)
    plt.yticks(rotation=0, fontsize=7)
    plt.tight_layout()
    _save(fig, save_path)
    return fig
