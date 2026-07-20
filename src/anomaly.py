"""Unsupervised anomaly detection (Isolation Forest) vs supervised labels."""

from __future__ import annotations

import argparse
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.config import BINARY_COL, FIGURES, METRICS, MODELS, RANDOM_STATE, ensure_dirs
from src.data_load import load_splits
from src.features import load_bundle, transform


def train_anomaly(prefix: str = "cicids") -> dict:
    ensure_dirs()
    train, _, test = load_splits(prefix=prefix)
    bundle = load_bundle(prefix)

    # Fit ONLY on benign traffic (semi-supervised novelty detection)
    benign = train[train[BINARY_COL] == 0]
    X_benign = transform(benign, bundle)
    X_test = transform(test, bundle)
    y_test = test[BINARY_COL].to_numpy()

    contamination = float(np.clip(train[BINARY_COL].mean(), 0.01, 0.3))
    model = IsolationForest(
        n_estimators=300,
        contamination=contamination,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    print(f"[anomaly] fitting IsolationForest on {len(benign):,} benign flows (contamination={contamination:.3f})")
    model.fit(X_benign)

    # decision_function: higher = more normal; convert to anomaly score
    raw = -model.decision_function(X_test)
    # map predictions: -1 anomaly -> 1 attack
    pred = (model.predict(X_test) == -1).astype(int)

    roc = float(roc_auc_score(y_test, raw))
    ap = float(average_precision_score(y_test, raw))

    joblib.dump(model, MODELS / f"{prefix}_isolation_forest.joblib")

    fpr, tpr, _ = roc_curve(y_test, raw)
    prec, rec, _ = precision_recall_curve(y_test, raw)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(fpr, tpr)
    axes[0].set_title(f"IsolationForest ROC (AUC={roc:.3f})")
    axes[0].set_xlabel("FPR")
    axes[0].set_ylabel("TPR")
    axes[1].plot(rec, prec)
    axes[1].set_title(f"IsolationForest PR (AP={ap:.3f})")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    fig.tight_layout()
    fig.savefig(FIGURES / f"{prefix}_isolation_forest_curves.png", dpi=150)
    plt.close(fig)

    out = {
        "model": "isolation_forest",
        "fit_on": "benign_only",
        "n_fit": int(len(benign)),
        "contamination": contamination,
        "test_roc_auc": roc,
        "test_avg_precision": ap,
        "anomaly_rate_test": float(pred.mean()),
    }
    with open(METRICS / f"{prefix}_anomaly.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[anomaly] test ROC-AUC={roc:.4f} AP={ap:.4f}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", default="cicids")
    args = parser.parse_args()
    train_anomaly(prefix=args.prefix)


if __name__ == "__main__":
    main()
