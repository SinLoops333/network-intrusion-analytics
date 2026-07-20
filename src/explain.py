"""SHAP explainability for the best tree-based model."""

from __future__ import annotations

import argparse
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import shap

from src.config import FIGURES, MAX_SHAP_SAMPLES, METRICS, MODELS, RANDOM_STATE, ensure_dirs
from src.data_load import load_splits
from src.features import load_bundle, transform


def run_shap(prefix: str = "sample", model_name: str | None = None) -> dict:
    ensure_dirs()
    with open(METRICS / f"{prefix}_model_results.json", encoding="utf-8") as f:
        results = json.load(f)
    model_name = model_name or results.get("best_model", "xgboost")
    # Prefer XGBoost for SHAP speed/stability unless caller forces another tree model
    if model_name not in {"xgboost", "random_forest", "decision_tree"}:
        model_name = "xgboost"
    if model_name == "random_forest" and (MODELS / f"{prefix}_xgboost.joblib").exists():
        # Auto-fallback: RF TreeExplainer is much slower; use XGB unless explicitly needed
        model_name = "xgboost"

    model = joblib.load(MODELS / f"{prefix}_{model_name}.joblib")
    bundle = load_bundle(prefix)
    _, _, test = load_splits(prefix=prefix)
    X_test = transform(test, bundle)

    rng = np.random.default_rng(RANDOM_STATE)
    n = min(MAX_SHAP_SAMPLES, len(X_test))
    idx = rng.choice(len(X_test), size=n, replace=False)
    X_sample = X_test[idx]

    print(f"[shap] explaining {model_name} on {n} samples ...")
    if model_name in {"xgboost", "random_forest", "decision_tree"}:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_sample)
        # Normalize to 2D (n_samples, n_features) for the positive class
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        shap_values = np.asarray(shap_values)
        if shap_values.ndim == 3:
            # (n_samples, n_features, n_classes) -> positive class
            shap_values = shap_values[:, :, -1]
    else:
        explainer = shap.Explainer(model.predict_proba, X_sample)
        sv = explainer(X_sample)
        shap_values = np.asarray(sv.values)
        if shap_values.ndim == 3:
            shap_values = shap_values[:, :, 1]

    mean_abs = np.abs(shap_values).mean(axis=0).ravel()
    order = np.argsort(mean_abs)[::-1]
    top = [
        {"feature": bundle.feature_names[int(i)], "mean_abs_shap": float(mean_abs[int(i)])}
        for i in order[:20]
    ]

    plt.figure(figsize=(9, 6))
    shap.summary_plot(
        shap_values,
        X_sample,
        feature_names=bundle.feature_names,
        show=False,
        max_display=15,
    )
    plt.tight_layout()
    plt.savefig(FIGURES / f"{prefix}_{model_name}_shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    # bar plot of top features
    top15 = top[:15]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh([t["feature"] for t in top15][::-1], [t["mean_abs_shap"] for t in top15][::-1], color="#2c5aa0")
    ax.set_title(f"Top SHAP Features — {model_name}")
    ax.set_xlabel("Mean |SHAP|")
    fig.tight_layout()
    fig.savefig(FIGURES / f"{prefix}_{model_name}_shap_bar.png", dpi=150)
    plt.close(fig)

    out = {"model": model_name, "n_samples": n, "top_features": top}
    with open(METRICS / f"{prefix}_shap.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[shap] wrote {FIGURES / f'{prefix}_{model_name}_shap_summary.png'}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", default="sample")
    parser.add_argument("--model", default=None)
    args = parser.parse_args()
    run_shap(prefix=args.prefix, model_name=args.model)


if __name__ == "__main__":
    main()
