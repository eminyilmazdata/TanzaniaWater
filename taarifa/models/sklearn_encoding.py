"""Numeric imputation + ordinal encoding for sklearn / NGBoost pipelines (no CV leakage)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OrdinalEncoder


def _num_cat_columns(X: pd.DataFrame, cat_cols: list[str]) -> tuple[list[str], list[str]]:
    cat_present = [c for c in cat_cols if c in X.columns]
    num_cols = [c for c in X.columns if c not in cat_present]
    return num_cols, cat_present


def encoded_feature_names(X: pd.DataFrame, cat_cols: list[str]) -> list[str]:
    """Column order used by ``fit_transform_*`` (numeric block then categoricals)."""
    num_cols, cats = _num_cat_columns(X, cat_cols)
    return num_cols + cats


def fit_transform_fold(
    X_train: pd.DataFrame,
    X_other: pd.DataFrame,
    *,
    cat_cols: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Fit SimpleImputer (median) on numeric columns and OrdinalEncoder on categoricals
    using **X_train only**, then transform both frames. Returns dense float arrays.
    """
    num_cols, cats = _num_cat_columns(X_train, cat_cols)
    blocks_tr: list[np.ndarray] = []
    blocks_o: list[np.ndarray] = []

    if num_cols:
        imputer = SimpleImputer(strategy="median")
        blocks_tr.append(imputer.fit_transform(X_train[num_cols]))
        blocks_o.append(imputer.transform(X_other[num_cols]))
    if cats:
        enc = OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1,
            dtype=np.float64,
        )
        Xt = X_train[cats].astype(str).fillna("__nan__")
        Xo = X_other[cats].astype(str).fillna("__nan__")
        blocks_tr.append(enc.fit_transform(Xt))
        blocks_o.append(enc.transform(Xo))

    if not blocks_tr:
        raise ValueError("No features after encoding")
    X_tr = np.hstack(blocks_tr).astype(np.float64)
    X_o = np.hstack(blocks_o).astype(np.float64)
    return X_tr, X_o


def fit_transform_full_train_test(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    *,
    cat_cols: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Fit on full training data, transform train and test (for final model)."""
    return fit_transform_fold(X_train, X_test, cat_cols=cat_cols)
