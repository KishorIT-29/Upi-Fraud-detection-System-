from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score


def calculate_metrics(y_true, y_pred, y_prob) -> dict[str, float]:
    """Compute evaluation metrics for a classifier."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
    }


def save_confusion_matrix(y_true, y_pred, output_path: Path) -> None:
    """Save a confusion matrix plot."""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Legitimate", "Fraud"])
    ax.set_yticklabels(["Legitimate", "Fraud"])
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="black")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_roc_curve(y_true, y_prob, output_path: Path) -> None:
    """Save the ROC curve plot."""
    from sklearn.metrics import roc_curve

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label="ROC Curve")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_title("ROC Curve")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_comparison_chart(results_df: pd.DataFrame, metric: str, output_path: Path) -> None:
    """Save a bar chart comparing models by a chosen metric."""
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(results_df["model"], results_df[metric], color="#1f77b4")
    ax.set_title(f"Model {metric.title()} Comparison")
    ax.set_ylabel(metric.title())
    ax.set_ylim(0, 1.05)
    ax.tick_params(axis="x", rotation=20)
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, height + 0.01, f"{height:.2f}", ha="center")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_results_csv(results_df: pd.DataFrame, output_path: Path) -> None:
    """Persist model comparison metrics to a CSV file."""
    results_df.to_csv(output_path, index=False)


def report_classification(y_true, y_pred) -> str:
    """Create a textual classification report."""
    return classification_report(y_true, y_pred, target_names=["Legitimate", "Fraud"])
