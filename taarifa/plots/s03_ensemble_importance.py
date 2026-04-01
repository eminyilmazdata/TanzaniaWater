"""
Stacked bar chart: one bar per ensemble sub-model, segments = relative feature importance.

Loads saved run artifacts under ``experiments/runs/<id>/model/`` and aligns importances to
feature names using the same training feature pipeline as ``s01_run_experiment``.

Example:
  python -m taarifa.plots.s03_ensemble_importance \\
    --runs experiments/runs/20260401_101146_xgboost_baseline \\
            experiments/runs/20260401_133552_rf_baseline \\
            experiments/runs/20260401_133832_ngboost_baseline \\
    --output-dir maps --output-name ensemble_importance_stacked.png

  python -m taarifa.plots.s03_ensemble_importance --chosen-blend experiments/ensembles/s03_chosen_blend.json \\
    --all-features

  python -m taarifa.plots.s03_ensemble_importance --chosen-blend experiments/ensembles/s03_chosen_blend.json \\
    --ensemble-blend-bar --all-features --output-name ensemble_importance_blend_bar.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from taarifa.data import load_test_frame, load_training_frames
from taarifa.features import (
    add_frequency_features,
    cat_feature_names,
    engineer_features,
    sanitize_categoricals,
)
from taarifa.models.sklearn_encoding import encoded_feature_names

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _build_engineered_frames(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    X_train_raw, y_raw, _ = load_training_frames(data_dir)
    X_test_raw, _ = load_test_frame(data_dir)
    del y_raw
    X_train = engineer_features(X_train_raw)
    X_test = engineer_features(X_test_raw)
    X_train_e, X_test_e = add_frequency_features(X_train, X_train, X_test)
    cat_f = cat_feature_names(X_train_e)
    X_train_e = sanitize_categoricals(X_train_e, cat_f)
    X_test_e = sanitize_categoricals(X_test_e, cat_f)
    return X_train_e, cat_f


def _importance_vector_to_map(
    names: list[str],
    imp: np.ndarray,
) -> dict[str, float]:
    if len(names) != len(imp):
        raise ValueError(f"Length mismatch: {len(names)} names vs {len(imp)} importances")
    return {n: float(v) for n, v in zip(names, imp)}


def _load_model_and_importance_map(
    run_dir: Path,
    model_type: str,
    X_train_e: pd.DataFrame,
    cat_f: list[str],
) -> dict[str, float]:
    model_dir = run_dir / "model"
    df_cols = list(X_train_e.columns)
    enc_names = encoded_feature_names(X_train_e, cat_f)

    if model_type == "catboost":
        from catboost import CatBoostClassifier

        path = model_dir / "final.cbm"
        m = CatBoostClassifier()
        m.load_model(str(path))
        imp = np.asarray(m.get_feature_importance(), dtype=float)
        return _importance_vector_to_map(df_cols, imp)

    if model_type == "lightgbm":
        import lightgbm as lgb

        path = model_dir / "final_lgbm.txt"
        booster = lgb.Booster(model_file=str(path))
        imp = np.asarray(
            booster.feature_importance(importance_type="gain"),
            dtype=float,
        )
        lgb_names = booster.feature_name()
        if lgb_names and len(lgb_names) == len(imp):
            raw = _importance_vector_to_map(list(lgb_names), imp)
            missing = [c for c in df_cols if c not in raw]
            if missing:
                raise ValueError(f"LightGBM feature names missing columns: {missing[:5]}...")
            return {c: raw[c] for c in df_cols}
        return _importance_vector_to_map(df_cols, imp)

    if model_type == "xgboost":
        from xgboost import XGBClassifier

        path = model_dir / "final_xgb.json"
        m = XGBClassifier()
        m.load_model(str(path))
        imp = np.asarray(m.feature_importances_, dtype=float)
        return _importance_vector_to_map(df_cols, imp)

    if model_type in ("random_forest", "extra_trees", "ngboost"):
        if model_type == "random_forest":
            path = model_dir / "final_rf.joblib"
        elif model_type == "extra_trees":
            path = model_dir / "final_et.joblib"
        else:
            path = model_dir / "final_ngb.joblib"
        m = joblib.load(path)
        imp = np.asarray(m.feature_importances_, dtype=float)
        if model_type == "ngboost" and imp.ndim == 2:
            imp = imp.mean(axis=0)
        return _importance_vector_to_map(enc_names, imp)

    raise ValueError(f"Unsupported model type: {model_type!r}")


def _normalize(d: dict[str, float]) -> dict[str, float]:
    s = sum(max(0.0, v) for v in d.values())
    if s <= 0:
        n = len(d)
        return {k: 1.0 / n for k in d}
    return {k: max(0.0, v) / s for k, v in d.items()}


def _blend_importances(
    rows: list[tuple[str, dict[str, float]]],
    weights: list[float],
) -> dict[str, float]:
    """Weighted sum of per-model normalized importances (weights should sum to 1)."""
    if len(rows) != len(weights):
        raise ValueError(
            f"weights length {len(weights)} != number of models {len(rows)}"
        )
    sw = float(sum(weights))
    if sw <= 0:
        raise ValueError("Blend weights must sum to a positive value")
    w = [float(x) / sw for x in weights]
    all_names: set[str] = set()
    for _, d in rows:
        all_names |= set(d.keys())
    out: dict[str, float] = {}
    for name in all_names:
        out[name] = sum(w[i] * rows[i][1].get(name, 0.0) for i in range(len(rows)))
    return out


def _short_feature_label(name: str, max_len: int = 22) -> str:
    if len(name) <= max_len:
        return name
    return name[: max_len - 1] + "…"


def _render_stacked_barh(
    df: pd.DataFrame,
    out_path: Path,
    *,
    dpi: int,
    figsize: tuple[float, float],
    all_features: bool,
    title: str,
    xlabel: str,
    ylabel: str,
) -> None:
    n_seg = df.shape[1]
    if n_seg <= 20:
        colors = list(plt.cm.tab20(np.linspace(0, 0.95, n_seg)))
    else:
        colors = [plt.cm.tab20((i % 20) / 19.0) for i in range(n_seg)]

    label_max = 28 if all_features else 22
    display_df = df.copy()
    display_df.columns = [_short_feature_label(str(c), max_len=label_max) for c in df.columns]

    fig, ax = plt.subplots(figsize=figsize)
    display_df.plot(
        kind="barh",
        stacked=True,
        ax=ax,
        color=colors,
        width=0.65,
        legend="reverse",
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xlim(0, 1.0)
    leg_kw: dict[str, Any] = {
        "bbox_to_anchor": (1.02, 1),
        "loc": "upper left",
        "title": "Features",
    }
    if all_features:
        leg_kw["fontsize"] = 5
        leg_kw["ncol"] = 2
    else:
        leg_kw["fontsize"] = 7
    ax.legend(**leg_kw)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _importance_dict_to_single_row_df(
    imp: dict[str, float],
    row_label: str,
    *,
    top_k: int,
    all_features: bool,
) -> pd.DataFrame:
    """Order by this dict's values (descending)."""
    s = pd.Series(imp).sort_values(ascending=False)
    if all_features:
        cols = list(s.index)
        row = {c: float(s[c]) for c in cols}
        df = pd.DataFrame([row], index=[row_label])
        return df[[c for c in cols if c in df.columns]]
    top_feats = list(s.head(top_k).index)
    other_name = "Other (remaining features)"
    row: dict[str, float] = {}
    s_other = 0.0
    for name, val in s.items():
        if name in top_feats:
            row[name] = float(val)
        else:
            s_other += float(val)
    row[other_name] = s_other
    cols = top_feats + [other_name]
    df = pd.DataFrame([row], index=[row_label])
    return df[[c for c in cols if c in df.columns]]


def plot_stacked_importance(
    rows: list[tuple[str, dict[str, float]]],
    out_path: Path,
    *,
    top_k: int,
    dpi: int,
    figsize: tuple[float, float],
    all_features: bool = False,
) -> None:
    """rows: (bar label, normalized importance dict)."""
    if not rows:
        raise ValueError("No models to plot")

    all_names = set()
    for _, d in rows:
        all_names |= set(d.keys())

    # Rank features by mean normalized importance across bars (sum across models)
    acc = {n: 0.0 for n in all_names}
    for _, d in rows:
        for n in all_names:
            acc[n] += d.get(n, 0.0)
    mean_imp = pd.Series(acc).sort_values(ascending=False)

    if all_features:
        plot_cols = list(mean_imp.index)
        data = []
        for _, d in rows:
            row = {n: float(d.get(n, 0.0)) for n in plot_cols}
            data.append(row)
    else:
        top_feats = list(mean_imp.head(top_k).index)
        other_name = "Other (remaining features)"
        plot_cols = top_feats + [other_name]
        data = []
        for _, d in rows:
            row: dict[str, float] = {}
            s_other = 0.0
            for n, v in d.items():
                if n in top_feats:
                    row[n] = v
                else:
                    s_other += v
            row[other_name] = s_other
            data.append(row)

    df = pd.DataFrame(data, index=[r[0] for r in rows])
    df = df[[c for c in plot_cols if c in df.columns]]

    title = "Feature importance by sub-model (normalized within each bar)"
    if all_features:
        title += " — all features"
    _render_stacked_barh(
        df,
        out_path,
        dpi=dpi,
        figsize=figsize,
        all_features=all_features,
        title=title,
        xlabel="Relative importance (sum = 1 per model)",
        ylabel="Model",
    )


def main() -> None:
    p = argparse.ArgumentParser(
        description="Stacked bar chart of feature importances for ensemble sub-models "
        "or one bar for a weighted blend.",
        epilog=(
            "zsh: if a multi-line paste fails with “number expected”, use one line, e.g. "
            "python -m taarifa.plots.s03_ensemble_importance "
            "--chosen-blend experiments/ensembles/s03_chosen_blend.json"
        ),
    )
    p.add_argument(
        "--runs",
        type=Path,
        nargs="*",
        default=None,
        help="Run directories (each with manifest.json and model/).",
    )
    p.add_argument(
        "--chosen-blend",
        type=Path,
        default=None,
        help="JSON with runs_order (e.g. experiments/ensembles/s03_chosen_blend.json); "
        "uses those paths if --runs is omitted.",
    )
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--output-dir", type=Path, default=Path("maps"))
    p.add_argument("--output-name", type=str, default="ensemble_importance_stacked.png")
    p.add_argument("--dpi", type=int, default=200)
    p.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Default mode only: number of named feature segments; rest pooled as 'Other'. "
        "Ignored with --all-features.",
    )
    p.add_argument(
        "--all-features",
        action="store_true",
        help="One segment per feature (no 'Other'); order by importance used for that plot.",
    )
    p.add_argument(
        "--ensemble-blend-bar",
        action="store_true",
        help="Single stacked bar: weighted blend of each sub-model's normalized importances "
        "(same weights as prediction blend; use JSON weights or --weights).",
    )
    p.add_argument(
        "--weights",
        type=float,
        nargs="+",
        default=None,
        help="Blend weights in run order; required for --ensemble-blend-bar if JSON has no weights.",
    )
    p.add_argument(
        "--blend-label",
        type=str,
        default="Ensemble (weighted blend)",
        help="Row label for the single bar when using --ensemble-blend-bar.",
    )
    p.add_argument(
        "--figsize",
        type=str,
        default=None,
        help="Figure size 'W,H' inches. Defaults depend on mode (see --help).",
    )
    args = p.parse_args()

    blend_blob: dict[str, Any] | None = None
    run_list: list[Path]
    if args.runs:
        run_list = list(args.runs)
    elif args.chosen_blend is not None:
        blend_path = (
            (REPO_ROOT / args.chosen_blend).resolve()
            if not args.chosen_blend.is_absolute()
            else args.chosen_blend.resolve()
        )
        blend_blob = json.loads(blend_path.read_text(encoding="utf-8"))
        run_list = [Path(p) for p in blend_blob["runs_order"]]
    else:
        p.error("Provide --runs ... or --chosen-blend <json>")

    weights: list[float] | None = None
    if args.weights is not None:
        weights = [float(x) for x in args.weights]
    elif blend_blob is not None and "weights" in blend_blob:
        weights = [float(x) for x in blend_blob["weights"]]

    if args.ensemble_blend_bar:
        if weights is None:
            p.error(
                "--ensemble-blend-bar requires weights in the chosen-blend JSON or --weights"
            )
        if len(weights) != len(run_list):
            p.error(
                f"Got {len(weights)} weights but {len(run_list)} runs; counts must match."
            )

    data_dir = (
        (REPO_ROOT / args.data_dir).resolve()
        if not args.data_dir.is_absolute()
        else args.data_dir.resolve()
    )
    X_train_e, cat_f = _build_engineered_frames(data_dir)

    rows: list[tuple[str, dict[str, float]]] = []
    for run in run_list:
        run_dir = (
            (REPO_ROOT / run).resolve()
            if not run.is_absolute()
            else run.resolve()
        )
        if not run_dir.is_dir():
            raise SystemExit(f"Not a directory: {run_dir}")
        manifest_path = run_dir / "manifest.json"
        if not manifest_path.is_file():
            raise SystemExit(f"Missing manifest: {manifest_path}")
        manifest: dict[str, Any] = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )
        model_type = str(manifest["model"])
        exp_name = str(manifest.get("experiment_name", run_dir.name))
        imp_map = _load_model_and_importance_map(
            run_dir, model_type, X_train_e, cat_f
        )
        norm = _normalize(imp_map)
        rows.append((exp_name, norm))
        print(f"{exp_name} ({model_type}): {len(imp_map)} features")

    if args.figsize is not None:
        w, h = (float(x.strip()) for x in args.figsize.split(","))
    elif args.ensemble_blend_bar:
        w, h = (14.0, 6.0) if args.all_features else (10.0, 4.0)
    elif args.all_features:
        w, h = 14.0, 8.0
    else:
        w, h = 10.0, 6.0
    out_dir = (
        (REPO_ROOT / args.output_dir).resolve()
        if not args.output_dir.is_absolute()
        else args.output_dir.resolve()
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / args.output_name

    if args.ensemble_blend_bar:
        blended = _blend_importances(rows, weights)
        df = _importance_dict_to_single_row_df(
            blended,
            args.blend_label,
            top_k=int(args.top_k),
            all_features=bool(args.all_features),
        )
        title = (
            "Ensemble feature importance (weighted blend of normalized sub-model importances)"
        )
        if args.all_features:
            title += " — all features"
        _render_stacked_barh(
            df,
            out_path,
            dpi=int(args.dpi),
            figsize=(w, h),
            all_features=bool(args.all_features),
            title=title,
            xlabel="Relative importance (sum = 1 for the ensemble bar)",
            ylabel="",
        )
    else:
        plot_stacked_importance(
            rows,
            out_path,
            top_k=int(args.top_k),
            dpi=int(args.dpi),
            figsize=(w, h),
            all_features=bool(args.all_features),
        )
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
