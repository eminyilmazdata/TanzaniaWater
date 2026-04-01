"""
Validate a submission CSV before upload: columns, row count, label strings, id alignment.

Usage:
  python -m taarifa.validation.s01_verify_submission \\
    --submission submission_ensemble.csv \\
    --reference-run experiments/runs/20260401_101146_xgboost_baseline \\
    --test-proba-run experiments/runs/20260401_101146_xgboost_baseline
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd


def load_manifest(run_dir: Path) -> dict:
    p = run_dir / "manifest.json"
    return json.loads(p.read_text(encoding="utf-8"))


def verify(
    submission_path: Path,
    *,
    reference_run: Path | None,
    test_proba_run: Path | None,
    expected_n_test: int | None,
) -> list[str]:
    errors: list[str] = []
    df = pd.read_csv(submission_path)

    if list(df.columns) != ["id", "status_group"]:
        errors.append(
            f"Expected columns ['id', 'status_group'], got {list(df.columns)}"
        )

    class_names: list[str] | None = None
    if reference_run is not None:
        m = load_manifest(reference_run)
        class_names = [str(c) for c in m["class_names"]]
        bad = df["status_group"].drop_duplicates()
        for v in bad:
            if v not in class_names:
                errors.append(
                    f"Unknown status_group {v!r}; allowed: {class_names}"
                )

    if expected_n_test is not None and len(df) != expected_n_test:
        errors.append(
            f"Expected {expected_n_test} rows, got {len(df)}"
        )

    if test_proba_run is not None:
        test_p = pd.read_csv(test_proba_run / "test_proba.csv")
        sub_ids = set(df["id"].astype(int))
        test_ids = set(test_p["id"].astype(int))
        if sub_ids != test_ids:
            only_sub = len(sub_ids - test_ids)
            only_test = len(test_ids - sub_ids)
            errors.append(
                f"id mismatch vs test_proba.csv: only_in_submission={only_sub}, only_in_test={only_test}"
            )
        if len(df) != len(test_p):
            errors.append(
                f"Row count {len(df)} != test_proba rows {len(test_p)}"
            )

    if df["id"].duplicated().any():
        errors.append("Duplicate id values in submission")

    return errors


def main() -> None:
    p = argparse.ArgumentParser(description="Validate submission CSV for Kaggle upload.")
    p.add_argument("--submission", type=Path, required=True)
    p.add_argument(
        "--reference-run",
        type=Path,
        default=None,
        help="Run dir with manifest.json (for class_names check).",
    )
    p.add_argument(
        "--test-proba-run",
        type=Path,
        default=None,
        help="Run dir with test_proba.csv (for id set / row count).",
    )
    p.add_argument(
        "--expected-rows",
        type=int,
        default=None,
        help="Override expected row count (e.g. 14850).",
    )
    args = p.parse_args()
    repo = Path.cwd()
    sub = (repo / args.submission).resolve() if not args.submission.is_absolute() else args.submission.resolve()
    ref = (
        (repo / args.reference_run).resolve()
        if args.reference_run and not args.reference_run.is_absolute()
        else args.reference_run.resolve()
        if args.reference_run
        else None
    )
    tpr = (
        (repo / args.test_proba_run).resolve()
        if args.test_proba_run and not args.test_proba_run.is_absolute()
        else args.test_proba_run.resolve()
        if args.test_proba_run
        else None
    )

    errs = verify(
        sub,
        reference_run=ref,
        test_proba_run=tpr,
        expected_n_test=args.expected_rows,
    )
    if errs:
        print("FAILED:", file=sys.stderr)
        for e in errs:
            print(f"  - {e}", file=sys.stderr)
        raise SystemExit(1)
    print("OK: submission passes checks.")


if __name__ == "__main__":
    main()
