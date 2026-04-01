"""
Blend test-set probabilities from multiple runs (same ``class_names`` in manifests).

Usage:
  python -m taarifa.ensemble \\
    --runs experiments/runs/run_a experiments/runs/run_b \\
    --weights 0.5 0.5 \\
    --output submission_ensemble.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_manifest(run_dir: Path) -> dict:
    p = run_dir / "manifest.json"
    if not p.is_file():
        raise FileNotFoundError(f"Missing manifest: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def load_test_proba(run_dir: Path) -> pd.DataFrame:
    csv_path = run_dir / "test_proba.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing test_proba.csv in {run_dir}")
    return pd.read_csv(csv_path)


def blend(
    run_dirs: list[Path],
    weights: list[float],
) -> tuple[pd.DataFrame, list[str]]:
    if len(run_dirs) != len(weights):
        raise ValueError("Number of --runs must match number of --weights")
    s = sum(weights)
    if s <= 0:
        raise ValueError("Sum of weights must be positive")
    wnorm = [w / s for w in weights]

    manifests = [load_manifest(d) for d in run_dirs]
    ref_classes = manifests[0]["class_names"]
    ref_proba_cols = manifests[0]["proba_columns"]
    for i, m in enumerate(manifests[1:], start=1):
        if m["class_names"] != ref_classes:
            raise ValueError(
                f"class_names mismatch between {run_dirs[0]} and {run_dirs[i]}"
            )
        if m["proba_columns"] != ref_proba_cols:
            raise ValueError(
                f"proba_columns mismatch between {run_dirs[0]} and {run_dirs[i]}"
            )

    dfs = [load_test_proba(d) for d in run_dirs]
    ids = dfs[0]["id"].values
    n_classes = len(ref_proba_cols)
    acc = np.zeros((len(ids), n_classes), dtype=np.float64)
    for df, w in zip(dfs, wnorm, strict=True):
        d = df.set_index("id").reindex(ids)
        if d.isna().any().any():
            raise ValueError(
                "test_proba id sets differ between runs; align test rows first."
            )
        block = np.column_stack([d[c].values for c in ref_proba_cols])
        acc += w * block

    pred_idx = np.argmax(acc, axis=1)
    labels = [ref_classes[i] for i in pred_idx]
    out = pd.DataFrame({"id": ids, "status_group": labels})
    return out, ref_classes


def main() -> None:
    p = argparse.ArgumentParser(description="Weighted average of test_proba from runs.")
    p.add_argument(
        "--runs",
        nargs="+",
        type=Path,
        required=True,
        help="Directories under experiments/runs/... containing manifest.json and test_proba.csv",
    )
    p.add_argument(
        "--weights",
        nargs="+",
        type=float,
        help="One weight per run (normalized to sum to 1). Default: equal.",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=Path("submission_ensemble.csv"),
        help="Output submission CSV path.",
    )
    args = p.parse_args()
    runs = [r.resolve() for r in args.runs]
    n = len(runs)
    if args.weights is None:
        weights = [1.0 / n] * n
    else:
        weights = list(args.weights)
        if len(weights) != n:
            raise SystemExit(
                f"Got {len(weights)} weight(s) but {n} run(s). "
                f"Pass one --weights value per directory in --runs. "
                f"If you used '...' as a placeholder, replace it with three real paths."
            )

    out, classes = blend(runs, weights)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f"Wrote {args.output} ({len(out)} rows), classes={classes}")


if __name__ == "__main__":
    main()
