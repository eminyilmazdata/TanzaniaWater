"""
Config-driven training run: writes experiments/runs/<run_id>/ artifacts.

Usage:
  python -m taarifa.training.s01_run_experiment --config configs/catboost_baseline.yaml
"""

from __future__ import annotations

import argparse
import json
import joblib
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from taarifa.data import load_test_frame, load_training_frames
from taarifa.models.catboost_pipeline import train_catboost
from taarifa.models.extratrees_pipeline import train_extra_trees
from taarifa.models.lgbm_pipeline import train_lightgbm
from taarifa.models.rf_pipeline import train_rf
from taarifa.models.xgb_pipeline import train_xgboost
from taarifa.reporting import write_run_diagnostics

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
RUNS_ROOT = REPO_ROOT / "experiments" / "runs"

DEFAULT_CONFIG: dict[str, Any] = {
    "experiment_name": "default",
    "model": "catboost",
    "data_dir": "data",
    "random_state": 42,
    "cv": {"n_splits": 5},
    "early_stopping_rounds": 50,
    "catboost": {
        "iterations": 900,
        "learning_rate": 0.055,
        "depth": 7,
        "l2_leaf_reg": 3.5,
        "min_data_in_leaf": 18,
        "bootstrap_type": "Bernoulli",
        "subsample": 0.85,
        "rsm": 0.85,
        "auto_class_weights": "Balanced",
    },
    "lightgbm": {
        "n_estimators": 2000,
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_child_samples": 20,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_alpha": 0.0,
        "reg_lambda": 0.0,
        "class_weight": "balanced",
    },
    "xgboost": {
        "n_estimators": 2000,
        "learning_rate": 0.05,
        "max_depth": 8,
        "min_child_weight": 1.0,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_alpha": 0.0,
        "reg_lambda": 1.0,
        "gamma": 0.0,
        "tree_method": "hist",
        "use_sample_weight_balanced": True,
    },
    "random_forest": {
        "n_estimators": 400,
        "max_depth": None,
        "min_samples_leaf": 2,
        "min_samples_split": 2,
        "max_features": "sqrt",
        "class_weight": "balanced",
    },
    "extra_trees": {
        "n_estimators": 400,
        "max_depth": None,
        "min_samples_leaf": 2,
        "min_samples_split": 2,
        "max_features": "sqrt",
        "class_weight": "balanced",
    },
    "ngboost": {
        "n_estimators": 500,
        "learning_rate": 0.05,
        "minibatch_frac": 1.0,
    },
}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in override.items():
        if (
            k in out
            and isinstance(out[k], dict)
            and isinstance(v, dict)
        ):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_resolved_config(config_path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if raw is None:
        raw = {}
    return deep_merge(DEFAULT_CONFIG, raw)


def _relative_if_under(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path.resolve())


def slugify(name: str) -> str:
    s = "".join(c if c.isalnum() or c in "-_" else "_" for c in name.strip())
    return "_".join(x for x in s.split("_") if x)[:80] or "run"


def git_commit(repo: Path) -> str | None:
    try:
        r = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if r.returncode == 0:
            return r.stdout.strip()
    except OSError:
        pass
    return None


def proba_dataframe(ids: pd.Series, proba: np.ndarray) -> pd.DataFrame:
    n = proba.shape[1]
    data: dict[str, Any] = {"id": ids.values}
    for i in range(n):
        data[f"proba_{i}"] = proba[:, i]
    return pd.DataFrame(data)


def run(config_path: Path, *, copy_submission_to_root: bool = True) -> Path:
    cfg = load_resolved_config(config_path)
    exp_name = str(cfg.get("experiment_name", "exp"))
    model_name = str(cfg.get("model", "catboost"))
    allowed = (
        "catboost",
        "lightgbm",
        "xgboost",
        "random_forest",
        "extra_trees",
        "ngboost",
    )
    if model_name not in allowed:
        raise ValueError(
            f"model must be one of {allowed}; got {model_name!r}"
        )

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_id = f"{ts}_{slugify(exp_name)}"
    run_dir = RUNS_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    data_dir = REPO_ROOT / str(cfg["data_dir"])
    X_train_raw, y_raw, train_ids = load_training_frames(data_dir)
    X_test_raw, test_ids = load_test_frame(data_dir)

    rs = int(cfg["random_state"])
    cv_n = int(cfg["cv"]["n_splits"])
    esr = int(cfg["early_stopping_rounds"])

    if model_name == "catboost":
        cat_params = dict(cfg["catboost"])
        cat_params["random_seed"] = rs
        result = train_catboost(
            X_train_raw,
            X_test_raw,
            y_raw,
            random_state=rs,
            cv_n_splits=cv_n,
            catboost_params=cat_params,
            early_stopping_rounds=esr,
        )
    elif model_name == "lightgbm":
        lgb_params = dict(cfg["lightgbm"])
        result = train_lightgbm(
            X_train_raw,
            X_test_raw,
            y_raw,
            random_state=rs,
            cv_n_splits=cv_n,
            lgbm_params=lgb_params,
            early_stopping_rounds=esr,
        )
    elif model_name == "xgboost":
        xgb_params = dict(cfg["xgboost"])
        result = train_xgboost(
            X_train_raw,
            X_test_raw,
            y_raw,
            random_state=rs,
            cv_n_splits=cv_n,
            xgb_params=xgb_params,
            early_stopping_rounds=esr,
        )
    elif model_name == "random_forest":
        rf_params = dict(cfg["random_forest"])
        result = train_rf(
            X_train_raw,
            X_test_raw,
            y_raw,
            random_state=rs,
            cv_n_splits=cv_n,
            rf_params=rf_params,
            early_stopping_rounds=esr,
        )
    elif model_name == "extra_trees":
        et_params = dict(cfg["extra_trees"])
        result = train_extra_trees(
            X_train_raw,
            X_test_raw,
            y_raw,
            random_state=rs,
            cv_n_splits=cv_n,
            et_params=et_params,
            early_stopping_rounds=esr,
        )
    else:
        from taarifa.models.ngboost_pipeline import train_ngboost

        ngb_params = dict(cfg["ngboost"])
        result = train_ngboost(
            X_train_raw,
            X_test_raw,
            y_raw,
            random_state=rs,
            cv_n_splits=cv_n,
            ngb_params=ngb_params,
            early_stopping_rounds=esr,
        )

    le = result.label_encoder
    class_names = le.classes_
    oof_pred = np.argmax(result.oof_proba, axis=1)
    oof_labels = le.inverse_transform(oof_pred)
    y_true_labels = le.inverse_transform(result.y_encoded)
    test_pred = np.argmax(result.test_proba, axis=1)
    test_labels = le.inverse_transform(test_pred)

    resolved_path = run_dir / "config.resolved.yaml"
    resolved_path.write_text(
        yaml.dump(cfg, default_flow_style=False, sort_keys=False),
        encoding="utf-8",
    )

    oof_df = proba_dataframe(train_ids, result.oof_proba)
    test_df = proba_dataframe(test_ids, result.test_proba)
    oof_df.to_csv(run_dir / "oof_proba.csv", index=False)
    test_df.to_csv(run_dir / "test_proba.csv", index=False)

    sub = pd.DataFrame({"id": test_ids, "status_group": test_labels})
    submission_path = run_dir / "submission.csv"
    sub.to_csv(submission_path, index=False)
    if copy_submission_to_root:
        sub.to_csv(REPO_ROOT / "submission.csv", index=False)

    model_dir = run_dir / "model"
    model_dir.mkdir(exist_ok=True)
    if model_name == "catboost":
        result.final_model.save_model(str(model_dir / "final.cbm"))
    elif model_name == "lightgbm":
        result.final_model.booster_.save_model(str(model_dir / "final_lgbm.txt"))
    elif model_name == "xgboost":
        result.final_model.save_model(str(model_dir / "final_xgb.json"))
    elif model_name == "random_forest":
        joblib.dump(result.final_model, model_dir / "final_rf.joblib")
    elif model_name == "extra_trees":
        joblib.dump(result.final_model, model_dir / "final_et.joblib")
    else:
        joblib.dump(result.final_model, model_dir / "final_ngb.joblib")

    commit = git_commit(REPO_ROOT)
    n_classes = len(class_names)
    manifest: dict[str, Any] = {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": commit,
        "config_path": _relative_if_under(config_path, REPO_ROOT),
        "experiment_name": exp_name,
        "model": model_name,
        "primary_metric": "oof_classification_rate",
        "oof_classification_rate": result.oof_classification_rate,
        "class_names": [str(c) for c in class_names],
        "proba_columns": [f"proba_{i}" for i in range(n_classes)],
        "n_train": int(len(train_ids)),
        "n_test": int(len(test_ids)),
        "cv_n_splits": cv_n,
        "median_best_iteration_cv": float(np.median(result.best_iterations))
        if result.best_iterations
        else None,
    }
    if model_name == "catboost":
        manifest["final_catboost_iterations"] = getattr(
            result.final_model, "tree_count_", None
        )
    elif model_name == "lightgbm":
        manifest["final_lgbm_n_estimators"] = int(result.final_model.n_estimators)
    elif model_name == "xgboost":
        manifest["final_xgb_n_estimators"] = int(result.final_model.n_estimators)
    elif model_name == "random_forest":
        manifest["final_rf_n_estimators"] = int(result.final_model.n_estimators)
    elif model_name == "extra_trees":
        manifest["final_et_n_estimators"] = int(result.final_model.n_estimators)
    else:
        manifest["final_ngb_n_estimators"] = int(
            getattr(result.final_model, "n_estimators_", result.final_model.n_estimators)
        )
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    metrics = {
        "oof_classification_rate": result.oof_classification_rate,
        "n_train": len(train_ids),
        "n_test": len(test_ids),
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    write_run_diagnostics(
        run_dir,
        oof_classification_rate=result.oof_classification_rate,
        y_true_labels=y_true_labels,
        oof_pred_labels=oof_labels,
        class_names=class_names,
        train_ids=train_ids,
        test_pred_labels=test_labels,
        submission_path=submission_path,
    )

    legacy = REPO_ROOT / "results"
    legacy.mkdir(exist_ok=True)
    for fn in (
        "summary.txt",
        "classification_report_oof.txt",
        "confusion_matrix_oof.csv",
        "oof_predictions.csv",
        "test_prediction_counts.csv",
    ):
        shutil.copy2(run_dir / fn, legacy / fn)

    print(f"\nRun directory: {run_dir}", flush=True)
    print(f"OOF classification rate: {result.oof_classification_rate:.6f}", flush=True)
    if copy_submission_to_root:
        print(f"Copied submission to {REPO_ROOT / 'submission.csv'}", flush=True)
    print(f"Copied diagnostics to {legacy}/", flush=True)

    return run_dir


def main() -> None:
    p = argparse.ArgumentParser(description="Train one experiment and save artifacts.")
    p.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "catboost_baseline.yaml",
        help="Path to YAML config (merged with built-in defaults).",
    )
    p.add_argument(
        "--no-copy-submission",
        action="store_true",
        help="Do not copy submission.csv to repo root.",
    )
    args = p.parse_args()
    config_path = args.config if args.config.is_absolute() else REPO_ROOT / args.config
    if not config_path.is_file():
        raise SystemExit(f"Config not found: {config_path}")
    run(config_path, copy_submission_to_root=not args.no_copy_submission)


if __name__ == "__main__":
    main()
