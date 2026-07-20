"""Model evaluation: ROC/AUC, PR, F1, confusion matrix, bootstrap CIs."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import FIGURES, N_BOOTSTRAP, RANDOM_STATE, ensure_dirs


def _bootstrap_metric(y_true, y_score, metric_fn, n_bootstrap: int = N_BOOTSTRAP) -> tuple[float, float, float]:
    rng = np.random.default_rng(RANDOM_STATE)
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    values = []
    n = len(y_true)
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        values.append(metric_fn(y_true[idx], y_score[idx]))
    arr = np.asarray(values)
    return float(arr.mean()), float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))


def evaluate_model(model, X, y, n_bootstrap: int = N_BOOTSTRAP) -> dict:
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[:, 1]
    else:
        proba = model.decision_function(X)
    pred = (proba >= 0.5).astype(int)

    roc = roc_auc_score(y, proba)
    roc_mean, roc_lo, roc_hi = _bootstrap_metric(y, proba, roc_auc_score, n_bootstrap=n_bootstrap)
    ap = average_precision_score(y, proba)

    return {
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc),
        "roc_auc_boot_mean": roc_mean,
        "roc_auc_ci_low": roc_lo,
        "roc_auc_ci_high": roc_hi,
        "avg_precision": float(ap),
    }


def save_evaluation_figures(model, X, y, prefix: str, model_name: str) -> None:
    ensure_dirs()
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[:, 1]
    else:
        proba = model.decision_function(X)
    pred = (proba >= 0.5).astype(int)

    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_predictions(y, proba, ax=ax)
    ax.set_title(f"ROC — {model_name}")
    fig.tight_layout()
    fig.savefig(FIGURES / f"{prefix}_{model_name}_roc.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    PrecisionRecallDisplay.from_predictions(y, proba, ax=ax)
    ax.set_title(f"Precision-Recall — {model_name}")
    fig.tight_layout()
    fig.savefig(FIGURES / f"{prefix}_{model_name}_pr.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(y, pred, display_labels=["Benign", "Attack"], ax=ax, cmap="Blues")
    ax.set_title(f"Confusion — {model_name}")
    fig.tight_layout()
    fig.savefig(FIGURES / f"{prefix}_{model_name}_cm.png", dpi=150)
    plt.close(fig)
