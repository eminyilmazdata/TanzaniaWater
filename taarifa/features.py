"""Feature engineering for waterpoint data."""

from __future__ import annotations

import numpy as np
import pandas as pd

FREQ_COLS = [
    "funder",
    "installer",
    "ward",
    "subvillage",
    "lga",
    "scheme_name",
    "wpt_name",
    "recorded_by",
    "scheme_management",
    "extraction_type",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["date_recorded"] = pd.to_datetime(out["date_recorded"], errors="coerce")
    out["year_recorded"] = out["date_recorded"].dt.year
    out["month_recorded"] = out["date_recorded"].dt.month
    out["dayofyear_recorded"] = out["date_recorded"].dt.dayofyear
    out = out.drop(columns=["date_recorded"])

    cy = out["construction_year"].replace(0, np.nan)
    out["age_years"] = out["year_recorded"] - cy

    out["longitude_invalid"] = (out["longitude"].abs() < 1e-6).astype(np.int8)
    out["latitude_invalid"] = (out["latitude"].abs() < 1e-6).astype(np.int8)
    out["population_missing"] = (out["population"] == 0).astype(np.int8)

    out["log_amount_tsh"] = np.log1p(out["amount_tsh"].clip(lower=0).astype(float))
    out["log_population"] = np.where(
        out["population"] > 0,
        np.log1p(out["population"].astype(float)),
        np.nan,
    )

    out["region_district"] = (
        out["region_code"].astype(str) + "_" + out["district_code"].astype(str)
    )

    for col in out.select_dtypes(include=["bool"]).columns:
        out[col] = out[col].astype("object").where(out[col].notna(), np.nan)

    return out


def add_frequency_features(ref: pd.DataFrame, *parts: pd.DataFrame) -> list[pd.DataFrame]:
    """Append freq_* columns using value shares computed from `ref` only."""
    n = max(len(ref), 1)
    outs: list[pd.DataFrame] = []
    for part in parts:
        d = part.copy()
        for c in FREQ_COLS:
            if c not in ref.columns:
                continue
            vc = ref[c].astype(str).value_counts() / n
            d[f"freq_{c}"] = d[c].astype(str).map(vc).fillna(0.0)
        outs.append(d)
    return outs


def cat_feature_names(X: pd.DataFrame) -> list[str]:
    return [c for c in X.columns if X[c].dtype == object or str(X[c].dtype) == "category"]


def sanitize_categoricals(X: pd.DataFrame, cat_cols: list[str]) -> pd.DataFrame:
    """CatBoost requires categoricals without NaN (use explicit string token)."""
    d = X.copy()
    for c in cat_cols:
        if c in d.columns:
            d[c] = d[c].fillna("__missing__").astype(str)
    return d
