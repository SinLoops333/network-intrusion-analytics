"""Data drift / distribution-shift analytics (PSI + KS tests)."""

from __future__ import annotations

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.config import BINARY_COL, FIGURES, METRICS, ensure_dirs
from src.data_load import load_splits
from src.features import feature_columns


def population_stability_index(expected: np.ndarray, actual: np.ndarray, buckets: int = 10) -> float:
    """PSI between two 1D continuous distributions."""
    expected = expected[np.isfinite(expected)]
    actual = actual[np.isfinite(actual)]
    if len(expected) < 50 or len(actual) < 50:
        return float("nan")
    qs = np.linspace(0, 1, buckets + 1)
    breaks = np.unique(np.quantile(expected, qs))
    if len(breaks) < 3:
        return 0.0
    exp_counts = np.histogram(expected, bins=breaks)[0].astype(float)
    act_counts = np.histogram(actual, bins=breaks)[0].astype(float)
    exp_perc = np.clip(exp_counts / exp_counts.sum(), 1e-4, None)
    act_perc = np.clip(act_counts / act_counts.sum(), 1e-4, None)
    return float(np.sum((act_perc - exp_perc) * np.log(act_perc / exp_perc)))


def run_drift(prefix: str = "cicids", top_n: int = 15) -> dict:
    ensure_dirs()
    train, _, test = load_splits(prefix=prefix)
    feats = feature_columns(train)
    # prioritize higher-variance features
    var = train[feats].var().sort_values(ascending=False)
    feats = list(var.head(min(40, len(var))).index)

    rows = []
    for f in feats:
        a = train[f].to_numpy(dtype=float)
        b = test[f].to_numpy(dtype=float)
        psi = population_stability_index(a, b)
        ks_stat, ks_p = ks_2samp(a[np.isfinite(a)], b[np.isfinite(b)])
        rows.append(
            {
                "feature": f,
                "psi": psi,
                "ks_stat": float(ks_stat),
                "ks_pvalue": float(ks_p),
                "drift_flag": bool(psi > 0.2 or ks_p < 0.01),
            }
        )
    drift_df = pd.DataFrame(rows).sort_values("psi", ascending=False)
    top = drift_df.head(top_n)

    # Attack-rate shift
    attack_shift = {
        "train_attack_rate": float(train[BINARY_COL].mean()),
        "test_attack_rate": float(test[BINARY_COL].mean()),
        "abs_delta": float(abs(train[BINARY_COL].mean() - test[BINARY_COL].mean())),
    }

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(top["feature"].iloc[::-1], top["psi"].iloc[::-1], color="#ef6c00")
    ax.axvline(0.1, color="gray", ls="--", label="PSI 0.1")
    ax.axvline(0.2, color="red", ls="--", label="PSI 0.2")
    ax.set_title("Feature Drift — Population Stability Index (train vs test)")
    ax.set_xlabel("PSI")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / f"{prefix}_drift_psi.png", dpi=150)
    plt.close(fig)

    out = {
        "attack_rate_shift": attack_shift,
        "n_features_checked": int(len(drift_df)),
        "n_drift_flags": int(drift_df["drift_flag"].sum()),
        "top_psi_features": top.to_dict(orient="records"),
        "interpretation": {
            "psi_lt_0.1": "no significant shift",
            "psi_0.1_to_0.2": "moderate shift — monitor",
            "psi_gt_0.2": "major shift — consider retrain",
        },
    }
    with open(METRICS / f"{prefix}_drift.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[drift] flags={out['n_drift_flags']} / {out['n_features_checked']} features")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", default="cicids")
    args = parser.parse_args()
    run_drift(prefix=args.prefix)


if __name__ == "__main__":
    main()
