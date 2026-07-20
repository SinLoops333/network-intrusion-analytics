"""Neural network (MLP) intrusion detector with training diagnostics."""

from __future__ import annotations

import argparse
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.neural_network import MLPClassifier

from src.config import FIGURES, METRICS, MODELS, RANDOM_STATE, ensure_dirs
from src.data_load import load_splits
from src.evaluate import evaluate_model, save_evaluation_figures
from src.features import prepare_xy, save_bundle


def train_neural_net(prefix: str = "cicids", apply_smote: bool = True) -> dict:
    ensure_dirs()
    train, val, test = load_splits(prefix=prefix)
    X_train, y_train, X_val, y_val, X_test, y_test, bundle = prepare_xy(
        train, val, test, apply_smote=apply_smote
    )
    save_bundle(bundle, prefix=prefix)

    # subsample for MLP speed on large SMOTE sets
    max_fit = 80_000
    if len(X_train) > max_fit:
        rng = np.random.default_rng(RANDOM_STATE)
        idx = rng.choice(len(X_train), size=max_fit, replace=False)
        X_fit, y_fit = X_train[idx], y_train[idx]
    else:
        X_fit, y_fit = X_train, y_train

    model = MLPClassifier(
        hidden_layer_sizes=(128, 64, 32),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        batch_size=256,
        learning_rate_init=1e-3,
        max_iter=40,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=5,
        random_state=RANDOM_STATE,
        verbose=False,
    )
    print(f"[neural] fitting MLP on {len(X_fit):,} rows ...")
    model.fit(X_fit, y_fit)

    val_m = evaluate_model(model, X_val, y_val, n_bootstrap=80)
    test_m = evaluate_model(model, X_test, y_test, n_bootstrap=120)
    save_evaluation_figures(model, X_test, y_test, prefix=prefix, model_name="mlp_neural_net")
    joblib.dump(model, MODELS / f"{prefix}_mlp_neural_net.joblib")

    # learning curve plot from loss_
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(model.loss_curve_, label="training loss")
    if getattr(model, "validation_scores_", None) is not None:
        ax.plot(model.validation_scores_, label="val score")
    ax.set_title("MLP Neural Net Training Curve")
    ax.set_xlabel("Epoch")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / f"{prefix}_mlp_learning_curve.png", dpi=150)
    plt.close(fig)

    out = {
        "model": "mlp_neural_net",
        "architecture": [128, 64, 32],
        "n_fit": int(len(X_fit)),
        "n_iter": int(model.n_iter_),
        "val": val_m,
        "test": test_m,
    }
    with open(METRICS / f"{prefix}_neural_net.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(
        f"[neural] test ROC-AUC={test_m['roc_auc']:.4f} "
        f"CI=[{test_m['roc_auc_ci_low']:.4f},{test_m['roc_auc_ci_high']:.4f}] "
        f"F1={test_m['f1']:.4f}"
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", default="cicids")
    parser.add_argument("--no-smote", action="store_true")
    args = parser.parse_args()
    train_neural_net(prefix=args.prefix, apply_smote=not args.no_smote)


if __name__ == "__main__":
    main()
