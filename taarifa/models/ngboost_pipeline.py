"""NGBoost multiclass training with OOF / test probabilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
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
class NgbTrainResult:
    oof_proba: np.ndarray
    test_proba: np.ndarray
    y_encoded: np.ndarray
    label_encoder: LabelEncoder
    oof_classification_rate: float
    final_model: Any
    best_iterations: list[int]


def _make_ngb(
    params: dict[str, Any],
    *,
    n_classes: int,
    n_estimators: int,
    random_state: int,
) -> Any:
    try:
        from ngboost import NGBClassifier
        from ngboost.distns import k_categorical
    except ImportError as e:
        raise ImportError(
            "The 'ngboost' package is required for model=ngboost. "
            "Install it in the same environment you use to run experiments, e.g. "
            "pip install 'ngboost>=0.5.0' or pip install -r requirements.txt"
        ) from e

    kw: dict[str, Any] = dict(
        Dist=k_categorical(n_classes),
        n_estimators=n_estimators,
        learning_rate=float(params.get("learning_rate", 0.05)),
        verbose=False,
        random_state=random_state,
    )
    if "minibatch_frac" in params:
        kw["minibatch_frac"] = float(params["minibatch_frac"])
    return NGBClassifier(**kw)


def train_ngboost(
    X_train_raw: pd.DataFrame,
    X_test_raw: pd.DataFrame,
    y_raw: pd.Series,
    *,
    random_state: int,
    cv_n_splits: int,
    ngb_params: dict[str, Any],
    early_stopping_rounds: int = 50,
) -> NgbTrainResult:
    X_train = engineer_features(X_train_raw)
    X_test = engineer_features(X_test_raw)

    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    n_classes = len(le.classes_)
    max_rounds = int(ngb_params.get("n_estimators", 500))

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
        Xm_tr, Xm_va = fit_transform_fold(X_tr_e, X_va_e, cat_cols=cat_f)

        model = _make_ngb(
            ngb_params,
            n_classes=n_classes,
            n_estimators=max_rounds,
            random_state=random_state + fold,
        )
        model.fit(
            Xm_tr,
            y_tr,
            X_val=Xm_va,
            Y_val=y_va,
            early_stopping_rounds=early_stopping_rounds,
        )
        oof_proba[va_idx] = model.predict_proba(Xm_va)
        bi = getattr(model, "best_val_loss_itr", None)
        if bi is not None:
            best_iters.append(int(bi))

    oof_pred = np.argmax(oof_proba, axis=1)
    oof_classification_rate = float((oof_pred == y).mean())

    X_train_e, X_test_e = add_frequency_features(X_train, X_train, X_test)
    cat_f = cat_feature_names(X_train_e)
    X_train_e = sanitize_categoricals(X_train_e, cat_f)
    X_test_e = sanitize_categoricals(X_test_e, cat_f)
    Xm_full, Xm_test = fit_transform_full_train_test(
        X_train_e, X_test_e, cat_cols=cat_f
    )

    final_trees = int(np.median(best_iters)) + 50 if best_iters else 200
    final_trees = max(100, min(final_trees, max_rounds))

    final = _make_ngb(
        ngb_params,
        n_classes=n_classes,
        n_estimators=final_trees,
        random_state=random_state,
    )
    final.fit(Xm_full, y)
    test_proba = final.predict_proba(Xm_test)

    return NgbTrainResult(
        oof_proba=oof_proba,
        test_proba=test_proba,
        y_encoded=y,
        label_encoder=le,
        oof_classification_rate=oof_classification_rate,
        final_model=final,
        best_iterations=list(best_iters),
    )
