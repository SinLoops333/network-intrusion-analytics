"""Feature preparation: scale, optional select, SMOTE for binary training."""

from __future__ import annotations

from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import StandardScaler

from src.config import BINARY_COL, LABEL_COL, MODELS, RANDOM_STATE, SMOTE_RATIO, ensure_dirs


@dataclass
class FeatureBundle:
    feature_names: list[str]
    scaler: StandardScaler


def feature_columns(df: pd.DataFrame) -> list[str]:
    cols = [
        c
        for c in df.select_dtypes(include=[np.number]).columns
        if c not in (BINARY_COL,)
    ]
    return cols


def fit_preprocessor(train: pd.DataFrame) -> FeatureBundle:
    feats = feature_columns(train)
    scaler = StandardScaler()
    scaler.fit(train[feats])
    return FeatureBundle(feature_names=feats, scaler=scaler)


def transform(df: pd.DataFrame, bundle: FeatureBundle) -> np.ndarray:
    X = df[bundle.feature_names]
    return bundle.scaler.transform(X)


def prepare_xy(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    apply_smote: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, FeatureBundle]:
    bundle = fit_preprocessor(train)
    X_train = transform(train, bundle)
    y_train = train[BINARY_COL].to_numpy()
    X_val = transform(val, bundle)
    y_val = val[BINARY_COL].to_numpy()
    X_test = transform(test, bundle)
    y_test = test[BINARY_COL].to_numpy()

    if apply_smote:
        # SMOTE only on training fold
        smote = SMOTE(sampling_strategy=SMOTE_RATIO, random_state=RANDOM_STATE)
        X_train, y_train = smote.fit_resample(X_train, y_train)
        print(f"[features] SMOTE train size -> {len(y_train):,} (attack rate={y_train.mean():.3f})")

    return X_train, y_train, X_val, y_val, X_test, y_test, bundle


def save_bundle(bundle: FeatureBundle, prefix: str = "sample") -> None:
    ensure_dirs()
    joblib.dump(bundle, MODELS / f"{prefix}_feature_bundle.joblib")


def load_bundle(prefix: str = "sample") -> FeatureBundle:
    return joblib.load(MODELS / f"{prefix}_feature_bundle.joblib")


def multiclass_labels(df: pd.DataFrame) -> np.ndarray:
    return df[LABEL_COL].astype(str).to_numpy()
