"""CatBoost training with OOF / test class probabilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

from taarifa.features import (
    add_frequency_features,
    cat_feature_names,
    engineer_features,
    sanitize_categoricals,
)


@dataclass
class TrainResult:
    oof_proba: np.ndarray  # (n_train, n_classes)
    test_proba: np.ndarray  # (n_test, n_classes)
    y_encoded: np.ndarray
    label_encoder: LabelEncoder
    oof_classification_rate: float
    final_model: CatBoostClassifier
    best_iterations: list[int]


def _make_catboost(params: dict[str, Any], *, early_stopping_rounds: int) -> CatBoostClassifier:
    return CatBoostClassifier(
        iterations=int(params.get("iterations", 900)),
        learning_rate=float(params.get("learning_rate", 0.055)),
        depth=int(params.get("depth", 7)),
        l2_leaf_reg=float(params.get("l2_leaf_reg", 3.5)),
        loss_function="MultiClass",
        eval_metric="Accuracy",
        random_seed=int(params.get("random_seed", 42)),
        verbose=False,
        early_stopping_rounds=early_stopping_rounds,
        auto_class_weights=params.get("auto_class_weights", "Balanced"),
        min_data_in_leaf=int(params.get("min_data_in_leaf", 18)),
        bootstrap_type=params.get("bootstrap_type", "Bernoulli"),
        subsample=float(params.get("subsample", 0.85)),
        rsm=float(params.get("rsm", 0.85)),
    )


def train_catboost(
    X_train_raw: pd.DataFrame,
    X_test_raw: pd.DataFrame,
    y_raw: pd.Series,
    *,
    random_state: int,
    cv_n_splits: int,
    catboost_params: dict[str, Any],
    early_stopping_rounds: int = 50,
) -> TrainResult:
    X_train = engineer_features(X_train_raw)
    X_test = engineer_features(X_test_raw)

    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    n_classes = len(le.classes_)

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
        model = _make_catboost(catboost_params, early_stopping_rounds=early_stopping_rounds)
        model.fit(
            X_tr_e,
            y_tr,
            cat_features=cat_f,
            eval_set=(X_va_e, y_va),
            verbose=False,
        )
        oof_proba[va_idx] = model.predict_proba(X_va_e)
        bi = model.get_best_iteration()
        if bi is not None and bi > 0:
            best_iters.append(int(bi))

    oof_pred = np.argmax(oof_proba, axis=1)
    oof_classification_rate = float((oof_pred == y).mean())

    X_train_e, X_test_e = add_frequency_features(X_train, X_train, X_test)
    cat_f = cat_feature_names(X_train_e)
    X_train_e = sanitize_categoricals(X_train_e, cat_f)
    X_test_e = sanitize_categoricals(X_test_e, cat_f)

    final_iters = int(np.median(best_iters)) + 80 if best_iters else 600
    final_iters = max(400, min(final_iters, 1100))

    final = _make_catboost(catboost_params, early_stopping_rounds=early_stopping_rounds)
    final.set_params(iterations=final_iters)
    final.fit(
        X_train_e,
        y,
        cat_features=cat_f,
        verbose=False,
    )
    test_proba = final.predict_proba(X_test_e)

    return TrainResult(
        oof_proba=oof_proba,
        test_proba=test_proba,
        y_encoded=y,
        label_encoder=le,
        oof_classification_rate=oof_classification_rate,
        final_model=final,
        best_iterations=list(best_iters),
    )
