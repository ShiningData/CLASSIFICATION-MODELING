"""Model evaluation — metrics, confusion matrix, PR curve."""

from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_model(model, X, y, dataset_name: str = "", threshold: float = 0.5, plot: bool = True) -> dict:
    """Compute key classification metrics and optionally plot confusion matrix + PR curve.

    Returns dict with recall, precision, f1, roc_auc, pr_auc.
    """
    y_prob = model.predict_proba(X)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    metrics = {
        "recall": recall_score(y, y_pred),
        "precision": precision_score(y, y_pred),
        "f1": f1_score(y, y_pred),
        "roc_auc": roc_auc_score(y, y_prob),
        "pr_auc": average_precision_score(y, y_prob),
    }

    print(f"\n{'=' * 52}")
    print(f"  {dataset_name} | threshold={threshold}")
    print(f"{'=' * 52}")
    for k, v in metrics.items():
        print(f"  {k:<12s}: {v:.4f}")
    print(f"\n{classification_report(y, y_pred, target_names=['Stayed', 'Exited'])}")

    if plot:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        ConfusionMatrixDisplay.from_predictions(
            y, y_pred, display_labels=["Stayed", "Exited"], ax=axes[0],
        )
        axes[0].set_title(f"Confusion Matrix - {dataset_name}")
        prec_vals, rec_vals, _ = precision_recall_curve(y, y_prob)
        axes[1].plot(rec_vals, prec_vals, color="darkorange")
        axes[1].set_xlabel("Recall")
        axes[1].set_ylabel("Precision")
        axes[1].set_title(f"PR Curve (AP={metrics['pr_auc']:.3f})")
        plt.tight_layout()
        plt.show()

    return metrics


def sweep_thresholds(model, X, y, low=0.1, high=0.6, step=0.05) -> pd.DataFrame:
    """Evaluate multiple thresholds on a dataset and return a comparison DataFrame."""
    y_prob = model.predict_proba(X)[:, 1]
    rows = []
    for t in np.arange(low, high, step):
        preds = (y_prob >= t).astype(int)
        rows.append({
            "threshold": round(t, 2),
            "recall": recall_score(y, preds),
            "precision": precision_score(y, preds),
            "f1": f1_score(y, preds),
        })
    return pd.DataFrame(rows)


def compare_models(results: dict[str, dict]) -> pd.DataFrame:
    """Build a comparison table from a dict of {model_name: metrics_dict}."""
    return pd.DataFrame(results).T
