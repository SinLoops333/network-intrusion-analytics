"""End-to-end pipeline: data -> classical ML -> AI/analytics expansions."""

from __future__ import annotations

import argparse

from src.anomaly import train_anomaly
from src.cluster import run_clustering
from src.config import ensure_dirs
from src.data_load import load_cicids, make_sample_dataset, save_splits, stratified_splits
from src.drift import run_drift
from src.eda import run_eda
from src.explain import run_shap
from src.genai_soc import run_genai_demo
from src.multiclass import train_multiclass
from src.neural_net import train_neural_net
from src.train import train_all


def run_pipeline(mode: str = "sample", max_rows: int = 50_000, apply_smote: bool = True) -> None:
    ensure_dirs()
    if mode == "sample":
        df = make_sample_dataset(n_rows=max_rows)
        prefix = "sample"
    else:
        df = load_cicids(max_rows=max_rows)
        prefix = "cicids"

    train, val, test = stratified_splits(df)
    save_splits(train, val, test, prefix=prefix)
    run_eda(prefix=prefix)
    train_all(prefix=prefix, apply_smote=apply_smote)
    run_shap(prefix=prefix)
    run_clustering(prefix=prefix)
    train_multiclass(prefix=prefix)
    train_anomaly(prefix=prefix)
    train_neural_net(prefix=prefix, apply_smote=apply_smote)
    run_drift(prefix=prefix)
    run_genai_demo(prefix=prefix, n_incidents=12)
    print(f"[pipeline] complete for prefix={prefix}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full intrusion-analytics pipeline")
    parser.add_argument("--mode", choices=["sample", "cicids"], default="sample")
    parser.add_argument("--max-rows", type=int, default=50_000)
    parser.add_argument("--no-smote", action="store_true")
    args = parser.parse_args()
    run_pipeline(mode=args.mode, max_rows=args.max_rows, apply_smote=not args.no_smote)


if __name__ == "__main__":
    main()
