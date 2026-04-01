"""
Enumerate non-empty subsets of six model runs, tune blend weights on OOF for each,
and rank combinations by OOF classification rate.

Expects a YAML mapping model keys to run directories (each with oof_proba.csv + manifest.json).

Usage:
  python -m taarifa.ensemble.s01_tune_combos \\
    --runs-yaml configs/ensemble_runs.yaml \\
    --labels data/TrainingSetLabels.csv \\
    --output experiments/ensembles/s01_combo_search.json

  # Export top-N only (no search):
  python -m taarifa.ensemble.s01_tune_combos \\
    --from-combo-search experiments/ensembles/s01_combo_search.json \\
    --export-top experiments/ensembles/s01_top_combinations.json --export-top-n 30

Keys in the YAML must be exactly:
  catboost, lightgbm, xgboost, random_forest, extra_trees, ngboost
"""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

MODEL_KEYS: tuple[str, ...] = (
    "catboost",
    "lightgbm",
    "xgboost",
    "random_forest",
    "extra_trees",
    "ngboost",
)


def load_manifest(run_dir: Path) -> dict[str, Any]:
    return json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))


def load_oof_proba(run_dir: Path) -> pd.DataFrame:
    return pd.read_csv(run_dir / "oof_proba.csv")


@dataclass(frozen=True)
class PreloadedOof:
    ids: list[Any]
    y_true: np.ndarray  # (n,)
    class_names: list[str]
    proba_cols: list[str]
    proba_by_model: dict[str, np.ndarray]  # (n, K) aligned to ids
    run_paths: dict[str, str]  # model key -> resolved path string


def preload_oofs(
    repo: Path,
    run_map: dict[str, str | Path],
    labels_path: Path,
) -> PreloadedOof:
    paths = {k: (repo / Path(run_map[k])).resolve() for k in MODEL_KEYS}
    for k, p in paths.items():
        if not p.is_dir():
            raise SystemExit(f"Missing or not a directory for {k}: {p}")

    manifests = {k: load_manifest(paths[k]) for k in MODEL_KEYS}
    ref = manifests["catboost"]
    proba_cols = ref["proba_columns"]
    class_names = ref["class_names"]
    name_to_idx = {c: j for j, c in enumerate(class_names)}

    for k in MODEL_KEYS:
        m = manifests[k]
        if m["class_names"] != class_names:
            raise SystemExit(f"class_names mismatch for {k}")
        if m["proba_columns"] != proba_cols:
            raise SystemExit(f"proba_columns mismatch for {k}")

    labels = pd.read_csv(labels_path)
    y_series = labels.set_index("id")["status_group"]
    y_encoded = y_series.map(name_to_idx)

    oof0 = load_oof_proba(paths["catboost"])
    ids = oof0["id"].tolist()
    y_aligned = y_encoded.reindex(ids)
    if y_aligned.isna().any():
        raise SystemExit("Some OOF ids missing from labels CSV.")
    y_true = y_aligned.values.astype(np.int64)

    K = len(proba_cols)
    proba_by_model: dict[str, np.ndarray] = {}
    for key in MODEL_KEYS:
        df = load_oof_proba(paths[key]).set_index("id").reindex(ids)
        if df[proba_cols].isna().any().any():
            raise SystemExit(f"oof_proba id/gap issue for {key}")
        proba_by_model[key] = np.column_stack(
            [df[c].values.astype(np.float64) for c in proba_cols]
        )

    return PreloadedOof(
        ids=ids,
        y_true=y_true,
        class_names=list(class_names),
        proba_cols=list(proba_cols),
        proba_by_model=proba_by_model,
        run_paths={k: str(paths[k]) for k in MODEL_KEYS},
    )


def oof_accuracy(blended: np.ndarray, y_true: np.ndarray) -> float:
    pred = np.argmax(blended, axis=1)
    return float((pred == y_true).mean())


def export_top(
    combo_report: dict[str, Any],
    *,
    top_n: int,
    source_path: Path,
) -> dict[str, Any]:
    """Slice ranked list from s01_combo_search.json into a slim top-N JSON."""
    ranked = combo_report.get("ranked")
    if not ranked:
        raise ValueError("Input JSON must contain a non-empty 'ranked' list")
    n = min(int(top_n), len(ranked))
    slice_ = ranked[:n]
    return {
        "description": "Top ensemble combinations by OOF classification rate (subset of s01 combo_search ranked list).",
        "source_combo_search": str(source_path.resolve()),
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "top_n_requested": int(top_n),
        "n_entries": n,
        "reference": {
            "runs_yaml": combo_report.get("runs_yaml"),
            "labels": combo_report.get("labels"),
            "run_paths_by_model": combo_report.get("run_paths_by_model"),
            "class_names": combo_report.get("class_names"),
            "search_settings": combo_report.get("settings"),
        },
        "best": combo_report.get("best"),
        "top_ranked": slice_,
    }


def tune_weights_for_stack(
    P: np.ndarray,
    y_true: np.ndarray,
    *,
    step: float,
    n_dirichlet: int,
    rng: np.random.Generator,
) -> tuple[float, list[float]]:
    """P shape (k, n, K). Returns best OOF rate and weights length k."""
    k = P.shape[0]
    if k == 1:
        acc = oof_accuracy(P[0], y_true)
        return acc, [1.0]

    if k == 2:
        best = -1.0
        best_w: list[float] = [0.5, 0.5]
        t = np.arange(0.0, 1.0 + step / 2, step)
        for w0 in t:
            w1 = 1.0 - w0
            blend = w0 * P[0] + w1 * P[1]
            sc = oof_accuracy(blend, y_true)
            if sc > best:
                best = sc
                best_w = [float(w0), float(w1)]
        return best, best_w

    best = -1.0
    best_w = (np.ones(k) / k).tolist()
    for _ in range(n_dirichlet):
        w = rng.dirichlet(np.ones(k))
        blend = np.tensordot(w, P, axes=(0, 0))
        sc = oof_accuracy(blend, y_true)
        if sc > best:
            best = sc
            best_w = w.tolist()
    return best, [float(x) for x in best_w]


def run_combo_search(
    data: PreloadedOof,
    *,
    min_size: int,
    max_size: int,
    step: float,
    samples: int,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    y = data.y_true
    results: list[dict[str, Any]] = []

    for r in range(min_size, max_size + 1):
        for combo in itertools.combinations(MODEL_KEYS, r):
            combo_list = list(combo)
            P = np.stack([data.proba_by_model[m] for m in combo_list], axis=0)
            n_dirichlet = max(1, int(samples * r))
            score, weights = tune_weights_for_stack(
                P, y, step=step, n_dirichlet=n_dirichlet, rng=rng
            )
            wmap = dict(zip(combo_list, weights, strict=True))
            run_dirs = [data.run_paths[m] for m in combo_list]
            ensemble_cli_weights = [wmap[m] for m in combo_list]
            results.append(
                {
                    "models": combo_list,
                    "n_models": r,
                    "oof_classification_rate": score,
                    "weights": wmap,
                    "run_dirs": run_dirs,
                    "ensemble_cli": {
                        "runs": run_dirs,
                        "weights": ensemble_cli_weights,
                    },
                }
            )

    results.sort(key=lambda x: x["oof_classification_rate"], reverse=True)
    return results


def main() -> None:
    p = argparse.ArgumentParser(
        description="Rank all OOF blend combinations of six model runs, "
        "or export top-N from an existing s01_combo_search.json."
    )
    p.add_argument(
        "--runs-yaml",
        type=Path,
        default=None,
        help="YAML with keys catboost, lightgbm, xgboost, random_forest, extra_trees, ngboost (required for search).",
    )
    p.add_argument(
        "--from-combo-search",
        type=Path,
        default=None,
        metavar="PATH",
        help="Load existing s01_combo_search.json and only write --export-top (skips search; requires --export-top).",
    )
    p.add_argument(
        "--labels",
        type=Path,
        default=Path("data/TrainingSetLabels.csv"),
        help="Training labels CSV (id, status_group).",
    )
    p.add_argument(
        "--min-size",
        type=int,
        default=1,
        help="Minimum subset size (1 = include single models).",
    )
    p.add_argument(
        "--max-size",
        type=int,
        default=6,
        help="Maximum subset size.",
    )
    p.add_argument(
        "--step",
        type=float,
        default=0.02,
        help="Grid step for pairs (2-model subsets).",
    )
    p.add_argument(
        "--samples",
        type=int,
        default=600,
        help="Base Dirichlet draws for subsets of size >= 3 (scaled by subset size).",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="RNG seed for Dirichlet search.",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/ensembles/s01_combo_search.json"),
        help="JSON report (full ranked list).",
    )
    p.add_argument(
        "--top",
        type=int,
        default=25,
        help="Print this many rows to stdout.",
    )
    p.add_argument(
        "--export-top",
        type=Path,
        default=None,
        help="Also write top-N combos to this JSON after search, or destination when using --from-combo-search.",
    )
    p.add_argument(
        "--export-top-n",
        type=int,
        default=30,
        help="How many ranked rows to include in --export-top (default 30).",
    )
    args = p.parse_args()
    repo = Path.cwd()

    if args.from_combo_search is not None:
        if args.export_top is None:
            p.error("--from-combo-search requires --export-top (output path for top-N JSON).")
        in_path = (
            (repo / args.from_combo_search).resolve()
            if not args.from_combo_search.is_absolute()
            else args.from_combo_search.resolve()
        )
        top_path = (
            (repo / args.export_top).resolve()
            if not args.export_top.is_absolute()
            else args.export_top.resolve()
        )
        data = json.loads(in_path.read_text(encoding="utf-8"))
        slim = export_top(data, top_n=int(args.export_top_n), source_path=in_path)
        top_path.parent.mkdir(parents=True, exist_ok=True)
        top_path.write_text(json.dumps(slim, indent=2), encoding="utf-8")
        print(f"Wrote {top_path} ({slim['n_entries']} entries)")
        return

    if args.runs_yaml is None:
        p.error("Provide --runs-yaml for combo search, or --from-combo-search to export top-N only.")

    yaml_path = (repo / args.runs_yaml).resolve() if not args.runs_yaml.is_absolute() else args.runs_yaml.resolve()
    labels_path = (repo / args.labels).resolve() if not args.labels.is_absolute() else args.labels.resolve()

    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise SystemExit("--runs-yaml must contain a mapping")
    for k in MODEL_KEYS:
        if k not in raw:
            raise SystemExit(f"Missing key {k!r} in {yaml_path}")

    data = preload_oofs(repo, raw, labels_path)
    rng = np.random.default_rng(int(args.seed))

    results = run_combo_search(
        data,
        min_size=int(args.min_size),
        max_size=int(args.max_size),
        step=float(args.step),
        samples=int(args.samples),
        rng=rng,
    )

    best = results[0]
    out_path = (repo / args.output).resolve() if not args.output.is_absolute() else args.output.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "n_train": len(data.ids),
        "class_names": data.class_names,
        "runs_yaml": str(yaml_path),
        "labels": str(labels_path),
        "run_paths_by_model": data.run_paths,
        "settings": {
            "min_size": int(args.min_size),
            "max_size": int(args.max_size),
            "step": float(args.step),
            "samples": int(args.samples),
            "seed": int(args.seed),
        },
        "best": best,
        "ranked": results,
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if args.export_top is not None:
        top_path = (
            (repo / args.export_top).resolve()
            if not args.export_top.is_absolute()
            else args.export_top.resolve()
        )
        top_path.parent.mkdir(parents=True, exist_ok=True)
        slim = export_top(
            report,
            top_n=int(args.export_top_n),
            source_path=out_path,
        )
        top_path.write_text(json.dumps(slim, indent=2), encoding="utf-8")
        print(f"Wrote top {slim['n_entries']} combos to {top_path}")

    print(f"Wrote {out_path} ({len(results)} combinations)\n")
    top_n = min(int(args.top), len(results))
    print(f"Top {top_n} by OOF classification rate:")
    for i, row in enumerate(results[:top_n], 1):
        models = "+".join(row["models"])
        print(f"  {i:3d}  {row['oof_classification_rate']:.6f}  {models}")

    print(f"\nBest: {best['oof_classification_rate']:.6f}")
    print(f"Models: {best['models']}")
    print(f"Weights: {best['weights']}")


if __name__ == "__main__":
    main()
