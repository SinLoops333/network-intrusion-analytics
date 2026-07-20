"""Load, clean, and split CICIDS2017 (or synthetic sample) data."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    BINARY_COL,
    CICIDS_EXPECTED_FILES,
    DATA_PROCESSED,
    DATA_RAW,
    DROP_ALWAYS,
    KNOWN_INF_COLS,
    LABEL_COL,
    LABEL_NORMALIZE,
    RANDOM_STATE,
    TEST_SIZE,
    VAL_SIZE,
    ensure_dirs,
)


def _strip_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df


def normalize_labels(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip()
    return s.map(lambda x: LABEL_NORMALIZE.get(x, x))


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Strip columns, drop ID-like fields, fix Inf/NaN, normalize labels."""
    df = _strip_columns(df)
    if LABEL_COL not in df.columns:
        # some mirrors use lowercase
        candidates = [c for c in df.columns if c.lower() == "label"]
        if not candidates:
            raise ValueError(f"No Label column found. Columns={list(df.columns)[:20]}...")
        df = df.rename(columns={candidates[0]: LABEL_COL})

    drop_cols = [c for c in DROP_ALWAYS if c in df.columns]
    df = df.drop(columns=drop_cols, errors="ignore")

    for col in KNOWN_INF_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # coerce remaining object features (except label) to numeric where possible
    for col in df.columns:
        if col == LABEL_COL:
            continue
        if df[col].dtype == object:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.replace([np.inf, -np.inf], np.nan)
    before = len(df)
    df = df.dropna()
    dropped = before - len(df)

    df[LABEL_COL] = normalize_labels(df[LABEL_COL])
    df[BINARY_COL] = (df[LABEL_COL] != "BENIGN").astype(int)

    # drop constant / near-constant columns
    nunique = df.nunique(dropna=False)
    const_cols = [c for c in nunique.index if c not in (LABEL_COL, BINARY_COL) and nunique[c] <= 1]
    if const_cols:
        df = df.drop(columns=const_cols)

    print(f"[clean] dropped {dropped:,} rows with NaN/Inf; removed {len(const_cols)} constant cols")
    return df.reset_index(drop=True)


def discover_csv_files(raw_dir: Path = DATA_RAW) -> list[Path]:
    # MachineLearningCSV.zip extracts into a nested folder (e.g. MachineLearningCVE/)
    files = sorted(raw_dir.rglob("*.csv"))
    if not files:
        raise FileNotFoundError(
            f"No CSV files under {raw_dir} (searched recursively).\n"
            "Download CICIDS2017 MachineLearningCSV from UNB/Kaggle/HuggingFace and unzip into data/raw/.\n"
            f"Expected names (approx): {CICIDS_EXPECTED_FILES}"
        )
    print(f"[load] found {len(files)} CSV file(s) under {raw_dir}")
    for fp in files:
        print(f"       - {fp.relative_to(raw_dir)}")
    return files


def load_cicids(
    raw_dir: Path = DATA_RAW,
    max_rows: int | None = None,
    sample_frac: float | None = None,
) -> pd.DataFrame:
    files = discover_csv_files(raw_dir)
    frames: list[pd.DataFrame] = []
    for fp in files:
        print(f"[load] reading {fp.name} ...")
        chunk = pd.read_csv(fp, low_memory=False)
        chunk = _strip_columns(chunk)
        frames.append(chunk)
    df = pd.concat(frames, ignore_index=True)
    print(f"[load] concatenated shape={df.shape}")

    df = clean_dataframe(df)

    if sample_frac is not None and 0 < sample_frac < 1:
        df = (
            df.groupby(BINARY_COL, group_keys=False)
            .apply(lambda g: g.sample(frac=sample_frac, random_state=RANDOM_STATE))
            .reset_index(drop=True)
        )
        print(f"[load] sampled frac={sample_frac} -> shape={df.shape}")

    if max_rows is not None and len(df) > max_rows:
        # stratified downsample for laptop-friendly runs
        parts = []
        for cls, g in df.groupby(BINARY_COL, sort=False):
            n = max(1, int(round(max_rows * len(g) / len(df))))
            n = min(n, len(g))
            parts.append(g.sample(n=n, random_state=RANDOM_STATE))
        df = pd.concat(parts, ignore_index=True)
        if len(df) > max_rows:
            df = df.sample(n=max_rows, random_state=RANDOM_STATE).reset_index(drop=True)
        # ensure label columns survived concat/sample
        if BINARY_COL not in df.columns:
            df[BINARY_COL] = (df[LABEL_COL] != "BENIGN").astype(int)
        print(f"[load] downsampled to max_rows={max_rows} -> shape={df.shape}")

    return df


def make_sample_dataset(n_rows: int = 50_000, random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """Synthetic CICIDS-like flows for offline development without the 1GB download."""
    rng = np.random.default_rng(random_state)
    n_benign = int(n_rows * 0.8)
    n_attack = n_rows - n_benign

    def _flows(n: int, attack: bool) -> pd.DataFrame:
        # Overlapping distributions so models get realistic (non-perfect) AUCs
        shift = 0.35 if attack else 0.0
        base = {
            "Flow Duration": rng.integers(1, 1_000_000, n),
            "Total Fwd Packets": rng.integers(1, 200, n),
            "Total Backward Packets": rng.integers(0, 200, n),
            "Total Length of Fwd Packets": rng.integers(0, 50_000, n),
            "Total Length of Bwd Packets": rng.integers(0, 50_000, n),
            "Fwd Packet Length Mean": rng.normal(160 - 40 * shift, 55, n),
            "Bwd Packet Length Mean": rng.normal(150 - 35 * shift, 55, n),
            "Flow Bytes/s": rng.normal(8_000 + 6_000 * shift, 5_000, n),
            "Flow Packets/s": rng.normal(80 + 50 * shift, 40, n),
            "Flow IAT Mean": rng.normal(8_000 - 3_000 * shift, 4_000, n),
            "Fwd IAT Mean": rng.normal(7_000, 3_000, n),
            "Bwd IAT Mean": rng.normal(7_000, 3_000, n),
            "Fwd PSH Flags": rng.integers(0, 2, n),
            "Bwd PSH Flags": rng.integers(0, 2, n),
            "Fwd Header Length": rng.integers(20, 200, n),
            "Bwd Header Length": rng.integers(20, 200, n),
            "Fwd Packets/s": rng.normal(40 + 20 * shift, 25, n),
            "Bwd Packets/s": rng.normal(35 + 15 * shift, 25, n),
            "Packet Length Mean": rng.normal(150 - 20 * shift, 45, n),
            "Packet Length Std": rng.normal(40 + 10 * shift, 20, n),
            "FIN Flag Count": rng.integers(0, 2, n),
            "SYN Flag Count": rng.integers(0, 4 if attack else 3, n),
            "RST Flag Count": rng.integers(0, 2, n),
            "PSH Flag Count": rng.integers(0, 2, n),
            "ACK Flag Count": rng.integers(0, 2, n),
            "URG Flag Count": rng.integers(0, 2, n),
            "Average Packet Size": rng.normal(155 - 15 * shift, 40, n),
            "Idle Mean": rng.normal(8e5 - 2e5 * shift, 3e5, n),
            "Active Mean": rng.normal(1e5 + 2e4 * shift, 5e4, n),
        }
        out = pd.DataFrame(base)
        if attack:
            kinds = rng.choice(
                ["DoS", "DDoS", "PortScan", "BruteForce", "Bot", "WebAttack"],
                size=n,
                p=[0.25, 0.2, 0.2, 0.15, 0.1, 0.1],
            )
            out[LABEL_COL] = kinds
        else:
            out[LABEL_COL] = "BENIGN"
        return out

    df = pd.concat([_flows(n_benign, False), _flows(n_attack, True)], ignore_index=True)
    df = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    df[BINARY_COL] = (df[LABEL_COL] != "BENIGN").astype(int)
    # clip negatives from normals
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].clip(lower=0)
    print(f"[sample] generated synthetic dataset shape={df.shape}")
    return df


def stratified_splits(
    df: pd.DataFrame,
    label: str = BINARY_COL,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_val, test = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df[label],
    )
    relative_val = VAL_SIZE / (1.0 - TEST_SIZE)
    train, val = train_test_split(
        train_val,
        test_size=relative_val,
        random_state=RANDOM_STATE,
        stratify=train_val[label],
    )
    print(f"[split] train={len(train):,} val={len(val):,} test={len(test):,}")
    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def save_splits(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, prefix: str = "cicids") -> None:
    ensure_dirs()
    train.to_parquet(DATA_PROCESSED / f"{prefix}_train.parquet", index=False)
    val.to_parquet(DATA_PROCESSED / f"{prefix}_val.parquet", index=False)
    test.to_parquet(DATA_PROCESSED / f"{prefix}_test.parquet", index=False)
    print(f"[save] wrote splits to {DATA_PROCESSED} with prefix={prefix}")


def load_splits(prefix: str = "cicids") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = pd.read_parquet(DATA_PROCESSED / f"{prefix}_train.parquet")
    val = pd.read_parquet(DATA_PROCESSED / f"{prefix}_val.parquet")
    test = pd.read_parquet(DATA_PROCESSED / f"{prefix}_test.parquet")
    return train, val, test


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare CICIDS2017 / sample dataset")
    parser.add_argument("--mode", choices=["cicids", "sample"], default="sample")
    parser.add_argument("--max-rows", type=int, default=100_000)
    parser.add_argument("--sample-frac", type=float, default=None)
    args = parser.parse_args()
    ensure_dirs()

    if args.mode == "sample":
        df = make_sample_dataset(n_rows=args.max_rows or 50_000)
        prefix = "sample"
    else:
        df = load_cicids(max_rows=args.max_rows, sample_frac=args.sample_frac)
        prefix = "cicids"

    train, val, test = stratified_splits(df)
    save_splits(train, val, test, prefix=prefix)
    print(df[LABEL_COL].value_counts().head(15))


if __name__ == "__main__":
    main()
