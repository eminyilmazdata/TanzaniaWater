"""XGBoost training with OOF / test class probabilities (same feature pipeline as CatBoost/LightGBM)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from taarifa.features import (
    add_frequency_features,
    cat_feature_names,
    engineer_features,
    sanitize_categoricals,
)


@dataclass
class XgbTrainResult:
    oof_proba: np.ndarray
    test_proba: np.ndarray
    y_encoded: np.ndarray
    label_encoder: LabelEncoder
    oof_classification_rate: float
    final_model: XGBClassifier
    best_iterations: list[int]


def _apply_train_categories(
    train: pd.DataFrame,
    other: pd.DataFrame | None,
    cat_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Train-only category levels for native categorical support in XGBoost."""
    t = train.copy()
    o = other.copy() if other is not None else None
    for c in cat_cols:
        if c not in t.columns:
            continue
        cats = pd.unique(t[c].astype(str))
        t[c] = pd.Categorical(t[c].astype(str), categories=cats)
        if o is not None:
            o[c] = pd.Categorical(o[c].astype(str), categories=cats)
    return t, o


def _make_xgb(
    params: dict[str, Any],
    *,
    n_estimators: int,
    random_state: int,
    early_stopping_rounds: int | None,
) -> XGBClassifier:
    kw: dict[str, Any] = dict(
        objective="multi:softprob",
        n_estimators=n_estimators,
        learning_rate=float(params.get("learning_rate", 0.05)),
        max_depth=int(params.get("max_depth", 8)),
        min_child_weight=float(params.get("min_child_weight", 1.0)),
        subsample=float(params.get("subsample", 0.85)),
        colsample_bytree=float(params.get("colsample_bytree", 0.85)),
        reg_alpha=float(params.get("reg_alpha", 0.0)),
        reg_lambda=float(params.get("reg_lambda", 1.0)),
        gamma=float(params.get("gamma", 0.0)),
        random_state=random_state,
        n_jobs=-1,
        tree_method=str(params.get("tree_method", "hist")),
        enable_categorical=True,
        eval_metric="mlogloss",
    )
    if early_stopping_rounds is not None:
        kw["early_stopping_rounds"] = early_stopping_rounds
    return XGBClassifier(**kw)


def train_xgboost(
    X_train_raw: pd.DataFrame,
    X_test_raw: pd.DataFrame,
    y_raw: pd.Series,
    *,
    random_state: int,
    cv_n_splits: int,
    xgb_params: dict[str, Any],
    early_stopping_rounds: int = 50,
) -> XgbTrainResult:
    X_train = engineer_features(X_train_raw)
    X_test = engineer_features(X_test_raw)

    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    n_classes = len(le.classes_)
    max_rounds = int(xgb_params.get("n_estimators", 2000))
    use_balanced = bool(xgb_params.get("use_sample_weight_balanced", True))

    oof_proba = np.zeros((len(y), n_classes), dtype=np.float64)
    best_iters: list[int] = []

    skf = StratifiedKFold(
        n_splits=cv_n_splits, shuffle=True, random_state=random_state
    )
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_train, y)):
        X_tr, X_va = X_train.iloc[tr_idx], X_train.iloc[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]
        X_tr_e, X_va_e = add_frequency_features(X_tr, X_tr, X_va)
        cat_f = cat_feature_names(X_tr_e)
        X_tr_e = sanitize_categoricals(X_tr_e, cat_f)
        X_va_e = sanitize_categoricals(X_va_e, cat_f)
        X_tr_e, X_va_e = _apply_train_categories(X_tr_e, X_va_e, cat_f)

        model = _make_xgb(
            xgb_params,
            n_estimators=max_rounds,
            random_state=random_state + fold,
            early_stopping_rounds=early_stopping_rounds,
        )
        fit_kw: dict[str, Any] = {
            "eval_set": [(X_va_e, y_va)],
            "verbose": False,
        }
        if use_balanced:
            fit_kw["sample_weight"] = compute_sample_weight("balanced", y_tr)
        model.fit(X_tr_e, y_tr, **fit_kw)
        oof_proba[va_idx] = model.predict_proba(X_va_e)
        bi = getattr(model, "best_iteration", None)
        if bi is not None and bi >= 0:
            best_iters.append(int(bi))

    oof_pred = np.argmax(oof_proba, axis=1)
    oof_classification_rate = float((oof_pred == y).mean())

    X_train_e, X_test_e = add_frequency_features(X_train, X_train, X_test)
    cat_f = cat_feature_names(X_train_e)
    X_train_e = sanitize_categoricals(X_train_e, cat_f)
    X_test_e = sanitize_categoricals(X_test_e, cat_f)
    X_train_e, X_test_e = _apply_train_categories(X_train_e, X_test_e, cat_f)

    final_trees = int(np.median(best_iters)) + 80 if best_iters else 600
    final_trees = max(200, min(final_trees, max_rounds))

    final = _make_xgb(
        xgb_params,
        n_estimators=final_trees,
        random_state=random_state,
        early_stopping_rounds=None,
    )
    fit_kw_final: dict[str, Any] = {"verbose": False}
    if use_balanced:
        fit_kw_final["sample_weight"] = compute_sample_weight("balanced", y)
    final.fit(X_train_e, y, **fit_kw_final)
    test_proba = final.predict_proba(X_test_e)

    return XgbTrainResult(
        oof_proba=oof_proba,
        test_proba=test_proba,
        y_encoded=y,
        label_encoder=le,
        oof_classification_rate=oof_classification_rate,
        final_model=final,
        best_iterations=list(best_iters),
    )
