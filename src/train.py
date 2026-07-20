"""Train binary classifiers: Logistic Regression, Decision Tree, Random Forest, XGBoost."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import METRICS, MODELS, RANDOM_STATE, ensure_dirs
from src.data_load import load_splits
from src.evaluate import evaluate_model, save_evaluation_figures
from src.features import prepare_xy, save_bundle


def build_models() -> dict:
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "decision_tree": DecisionTreeClassifier(
            max_depth=12,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=16,
            n_jobs=-1,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
        ),
        "xgboost": XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def train_all(prefix: str = "sample", apply_smote: bool = True) -> dict:
    ensure_dirs()
    train, val, test = load_splits(prefix=prefix)
    X_train, y_train, X_val, y_val, X_test, y_test, bundle = prepare_xy(
        train, val, test, apply_smote=apply_smote
    )
    save_bundle(bundle, prefix=prefix)

    results = {}
    models = build_models()
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)

    for name, model in models.items():
        print(f"[train] fitting {name} ...")
        model.fit(X_train, y_train)
        cv_auc = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        val_metrics = evaluate_model(model, X_val, y_val, n_bootstrap=100)
        test_metrics = evaluate_model(model, X_test, y_test, n_bootstrap=200)
        results[name] = {
            "cv_roc_auc_mean": float(cv_auc.mean()),
            "cv_roc_auc_std": float(cv_auc.std()),
            "val": val_metrics,
            "test": test_metrics,
        }
        joblib.dump(model, MODELS / f"{prefix}_{name}.joblib")
        save_evaluation_figures(model, X_test, y_test, prefix=prefix, model_name=name)
        print(
            f"  test ROC-AUC={test_metrics['roc_auc']:.4f} "
            f"[{test_metrics['roc_auc_ci_low']:.4f}, {test_metrics['roc_auc_ci_high']:.4f}] "
            f"F1={test_metrics['f1']:.4f}"
        )

    # pick best by test ROC-AUC
    best_name = max(results, key=lambda k: results[k]["test"]["roc_auc"])
    results["best_model"] = best_name
    with open(METRICS / f"{prefix}_model_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[train] best model={best_name}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", default="sample", choices=["sample", "cicids"])
    parser.add_argument("--no-smote", action="store_true")
    args = parser.parse_args()
    train_all(prefix=args.prefix, apply_smote=not args.no_smote)


if __name__ == "__main__":
    main()
