"""Unsupervised clustering of attack traffic (KMeans + optional DBSCAN summary)."""

from __future__ import annotations

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from src.config import BINARY_COL, FIGURES, LABEL_COL, METRICS, N_CLUSTERS, RANDOM_STATE, ensure_dirs
from src.data_load import load_splits
from src.features import fit_preprocessor, transform


def run_clustering(prefix: str = "sample", n_clusters: int = N_CLUSTERS) -> dict:
    ensure_dirs()
    train, _, _ = load_splits(prefix=prefix)
    attacks = train[train[BINARY_COL] == 1].copy()
    if len(attacks) < n_clusters * 5:
        raise ValueError(f"Not enough attack rows ({len(attacks)}) for clustering")

    bundle = fit_preprocessor(attacks)
    X = transform(attacks, bundle)

    km = KMeans(n_clusters=n_clusters, random_state=RANDOM_STATE, n_init=10)
    labels = km.fit_predict(X)
    sil = float(silhouette_score(X, labels)) if len(np.unique(labels)) > 1 else float("nan")

    attacks = attacks.assign(cluster=labels)
    crosstab = pd.crosstab(attacks["cluster"], attacks[LABEL_COL])

    # PCA scatter
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    xy = pca.fit_transform(X)
    fig, ax = plt.subplots(figsize=(7, 5))
    scatter = ax.scatter(xy[:, 0], xy[:, 1], c=labels, cmap="tab10", s=8, alpha=0.7)
    ax.set_title(f"Attack Traffic Clusters (KMeans k={n_clusters}, silhouette={sil:.3f})")
    ax.set_xlabel("PCA-1")
    ax.set_ylabel("PCA-2")
    fig.colorbar(scatter, ax=ax, label="cluster")
    fig.tight_layout()
    fig.savefig(FIGURES / f"{prefix}_attack_clusters_pca.png", dpi=150)
    plt.close(fig)

    # cluster vs label heatmap
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.heatmap(crosstab, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_title("Cluster × Attack-Type Counts")
    fig.tight_layout()
    fig.savefig(FIGURES / f"{prefix}_cluster_label_heatmap.png", dpi=150)
    plt.close(fig)

    out = {
        "n_attacks": int(len(attacks)),
        "n_clusters": n_clusters,
        "silhouette": sil,
        "cluster_sizes": {str(k): int(v) for k, v in pd.Series(labels).value_counts().sort_index().items()},
        "crosstab": crosstab.to_dict(),
    }
    with open(METRICS / f"{prefix}_clustering.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"[cluster] silhouette={sil:.3f}; figures saved")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", default="sample")
    parser.add_argument("--k", type=int, default=N_CLUSTERS)
    args = parser.parse_args()
    run_clustering(prefix=args.prefix, n_clusters=args.k)


if __name__ == "__main__":
    main()
