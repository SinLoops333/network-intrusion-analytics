"""Exploratory data analysis and figure generation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import BINARY_COL, FIGURES, LABEL_COL, METRICS, ensure_dirs
from src.data_load import load_splits


def class_balance(df: pd.DataFrame) -> pd.DataFrame:
    counts = df[LABEL_COL].value_counts(dropna=False).rename("count").to_frame()
    counts["pct"] = counts["count"] / counts["count"].sum()
    return counts


def plot_class_balance(df: pd.DataFrame, out: Path) -> None:
    counts = class_balance(df).head(15)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(x=counts.index.astype(str), y=counts["count"], ax=ax, color="#2c5aa0")
    ax.set_title("Attack / Label Distribution")
    ax.set_xlabel("Label")
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_binary_balance(df: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    vc = df[BINARY_COL].value_counts().sort_index()
    ax.bar(["Benign", "Attack"], vc.values, color=["#4caf50", "#c62828"])
    ax.set_title("Binary Class Balance")
    ax.set_ylabel("Count")
    for i, v in enumerate(vc.values):
        ax.text(i, v, f"{v:,}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_correlation_heatmap(df: pd.DataFrame, out: Path, top_n: int = 20) -> None:
    num = df.select_dtypes(include="number").drop(columns=[BINARY_COL], errors="ignore")
    # pick top variance features for readability
    variances = num.var().sort_values(ascending=False)
    cols = list(variances.head(top_n).index)
    corr = num[cols].corr()
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(corr, cmap="vlag", center=0, ax=ax, square=True)
    ax.set_title(f"Feature Correlation (top-{top_n} variance)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_feature_distributions(df: pd.DataFrame, out: Path, features: list[str] | None = None) -> None:
    if features is None:
        candidates = [
            "Flow Duration",
            "Flow Bytes/s",
            "Flow Packets/s",
            "Packet Length Mean",
            "SYN Flag Count",
            "Idle Mean",
        ]
        features = [c for c in candidates if c in df.columns][:4]
    if not features:
        return
    fig, axes = plt.subplots(1, len(features), figsize=(4 * len(features), 3.5))
    if len(features) == 1:
        axes = [axes]
    for ax, feat in zip(axes, features):
        for label, color in [(0, "#4caf50"), (1, "#c62828")]:
            subset = df.loc[df[BINARY_COL] == label, feat]
            sns.kdeplot(subset.clip(upper=subset.quantile(0.99)), ax=ax, color=color, label="Attack" if label else "Benign")
        ax.set_title(feat)
        ax.legend(fontsize=8)
    fig.suptitle("Feature Distributions by Class (99th pct clip)", y=1.02)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_eda(prefix: str = "sample") -> dict:
    ensure_dirs()
    train, _, _ = load_splits(prefix=prefix)
    plot_class_balance(train, FIGURES / f"{prefix}_label_distribution.png")
    plot_binary_balance(train, FIGURES / f"{prefix}_binary_balance.png")
    plot_correlation_heatmap(train, FIGURES / f"{prefix}_correlation.png")
    plot_feature_distributions(train, FIGURES / f"{prefix}_feature_distributions.png")

    summary = {
        "prefix": prefix,
        "n_train": int(len(train)),
        "n_features": int(train.select_dtypes(include="number").shape[1] - 1),
        "attack_rate": float(train[BINARY_COL].mean()),
        "label_counts": class_balance(train).to_dict()["count"],
    }
    METRICS.mkdir(parents=True, exist_ok=True)
    with open(METRICS / f"{prefix}_eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"[eda] wrote figures to {FIGURES} and summary to metrics/")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", default="sample", choices=["sample", "cicids"])
    args = parser.parse_args()
    run_eda(prefix=args.prefix)


if __name__ == "__main__":
    main()
