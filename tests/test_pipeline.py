from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import BINARY_COL, LABEL_COL
from src.data_load import clean_dataframe, make_sample_dataset, stratified_splits
from src.evaluate import evaluate_model
from src.features import prepare_xy
from sklearn.ensemble import RandomForestClassifier


def test_sample_dataset_and_splits():
    df = make_sample_dataset(n_rows=2000)
    assert LABEL_COL in df.columns
    assert BINARY_COL in df.columns
    assert set(df[BINARY_COL].unique()) <= {0, 1}
    train, val, test = stratified_splits(df)
    assert len(train) + len(val) + len(test) == len(df)


def test_clean_handles_inf():
    df = make_sample_dataset(n_rows=500)
    df.loc[0, "Flow Bytes/s"] = np.inf
    df.loc[1, "Flow Packets/s"] = -np.inf
    cleaned = clean_dataframe(df)
    assert np.isfinite(cleaned.select_dtypes(include=[np.number])).all().all()


def test_train_tiny_rf():
    df = make_sample_dataset(n_rows=1500)
    train, val, test = stratified_splits(df)
    X_train, y_train, X_val, y_val, X_test, y_test, _ = prepare_xy(train, val, test, apply_smote=True)
    model = RandomForestClassifier(n_estimators=20, random_state=42)
    model.fit(X_train, y_train)
    metrics = evaluate_model(model, X_test, y_test, n_bootstrap=20)
    assert 0.5 <= metrics["roc_auc"] <= 1.0
    assert "roc_auc_ci_low" in metrics
