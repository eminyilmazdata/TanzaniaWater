"""RandomForest training with OOF / test probabilities (ordinal-encoded categoricals)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

from taarifa.features import (
    add_frequency_features,
    cat_feature_names,
    engineer_features,
    sanitize_categoricals,
)
from taarifa.models.sklearn_encoding import fit_transform_fold, fit_transform_full_train_test


@dataclass
class RfTrainResult:
    oof_proba: np.ndarray
    test_proba: np.ndarray
    y_encoded: np.ndarray
    label_encoder: LabelEncoder
    oof_classification_rate: float
    final_model: RandomForestClassifier
    best_iterations: list[int]


def _make_rf(params: dict[str, Any], *, random_state: int) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=int(params.get("n_estimators", 300)),
        max_depth=params.get("max_depth"),  # None = expand
        min_samples_leaf=int(params.get("min_samples_leaf", 1)),
        min_samples_split=int(params.get("min_samples_split", 2)),
        max_features=params.get("max_features", "sqrt"),
        class_weight=params.get("class_weight", "balanced"),
        random_state=random_state,
        n_jobs=-1,
    )


def train_rf(
    X_train_raw: pd.DataFrame,
    X_test_raw: pd.DataFrame,
    y_raw: pd.Series,
    *,
    random_state: int,
    cv_n_splits: int,
    rf_params: dict[str, Any],
    early_stopping_rounds: int = 50,  # unused; kept for API parity with other trainers
) -> RfTrainResult:
    del early_stopping_rounds  # RF has no early stopping in this wrapper

    X_train = engineer_features(X_train_raw)
    X_test = engineer_features(X_test_raw)

    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    n_classes = len(le.classes_)

    oof_proba = np.zeros((len(y), n_classes), dtype=np.float64)

    skf = StratifiedKFold(
        n_splits=cv_n_splits, shuffle=True, random_state=random_state
    )
    for tr_idx, va_idx in skf.split(X_train, y):
        X_tr, X_va = X_train.iloc[tr_idx], X_train.iloc[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]
        X_tr_e, X_va_e = add_frequency_features(X_tr, X_tr, X_va)
        cat_f = cat_feature_names(X_tr_e)
        X_tr_e = sanitize_categoricals(X_tr_e, cat_f)
        X_va_e = sanitize_categoricals(X_va_e, cat_f)
        Xm_tr, Xm_va = fit_transform_fold(X_tr_e, X_va_e, cat_cols=cat_f)

        model = _make_rf(rf_params, random_state=random_state)
        model.fit(Xm_tr, y_tr)
        oof_proba[va_idx] = model.predict_proba(Xm_va)

    oof_pred = np.argmax(oof_proba, axis=1)
    oof_classification_rate = float((oof_pred == y).mean())

    X_train_e, X_test_e = add_frequency_features(X_train, X_train, X_test)
    cat_f = cat_feature_names(X_train_e)
    X_train_e = sanitize_categoricals(X_train_e, cat_f)
    X_test_e = sanitize_categoricals(X_test_e, cat_f)
    Xm_full, Xm_test = fit_transform_full_train_test(
        X_train_e, X_test_e, cat_cols=cat_f
    )

    final = _make_rf(rf_params, random_state=random_state)
    final.fit(Xm_full, y)
    test_proba = final.predict_proba(Xm_test)

    return RfTrainResult(
        oof_proba=oof_proba,
        test_proba=test_proba,
        y_encoded=y,
        label_encoder=le,
        oof_classification_rate=oof_classification_rate,
        final_model=final,
        best_iterations=[],
    )
