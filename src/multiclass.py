"""Multiclass attack-type classifier + threshold / cost analysis helpers."""

from __future__ import annotations

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from src.config import LABEL_COL, METRICS, MODELS, RANDOM_STATE, ensure_dirs
from src.data_load import load_splits
from src.features import load_bundle, transform


def train_multiclass(prefix: str = "cicids") -> dict:
    ensure_dirs()
    train, val, test = load_splits(prefix=prefix)
    bundle = load_bundle(prefix)

    le = LabelEncoder()
    y_train = le.fit_transform(train[LABEL_COL].astype(str))
    y_val = le.transform(val[LABEL_COL].astype(str))
    y_test = le.transform(test[LABEL_COL].astype(str))

    X_train = transform(train, bundle)
    X_val = transform(val, bundle)
    X_test = transform(test, bundle)

    model = XGBClassifier(
        n_estimators=250,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="multi:softprob",
        num_class=len(le.classes_),
        eval_metric="mlogloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    print(f"[multiclass] training on {len(X_train):,} rows, {len(le.classes_)} classes ...")
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    pred = model.predict(X_test)
    labels_idx = list(range(len(le.classes_)))
    report = classification_report(
        y_test,
        pred,
        labels=labels_idx,
        target_names=list(le.classes_),
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_test, pred, labels=labels_idx).tolist()
    macro_f1 = float(f1_score(y_test, pred, average="macro", labels=labels_idx, zero_division=0))
    weighted_f1 = float(f1_score(y_test, pred, average="weighted", labels=labels_idx, zero_division=0))

    joblib.dump(model, MODELS / f"{prefix}_multiclass_xgb.joblib")
    joblib.dump(le, MODELS / f"{prefix}_label_encoder.joblib")

    out = {
        "n_classes": int(len(le.classes_)),
        "classes": list(le.classes_),
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "report": report,
        "confusion_matrix": cm,
    }
    with open(METRICS / f"{prefix}_multiclass.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[multiclass] macro_f1={macro_f1:.4f} weighted_f1={weighted_f1:.4f}")
    return out


def threshold_sweep(
    y_true: np.ndarray,
    proba: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.95, 19)
    rows = []
    for t in thresholds:
        pred = (proba >= t).astype(int)
        rows.append(
            {
                "threshold": float(t),
                "precision": float(precision_score(y_true, pred, zero_division=0)),
                "recall": float(recall_score(y_true, pred, zero_division=0)),
                "f1": float(f1_score(y_true, pred, zero_division=0)),
                "accuracy": float(accuracy_score(y_true, pred)),
                "alerts": int(pred.sum()),
                "alert_rate": float(pred.mean()),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", default="cicids")
    args = parser.parse_args()
    train_multiclass(prefix=args.prefix)


if __name__ == "__main__":
    main()
