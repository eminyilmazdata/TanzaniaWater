"""
Refine OOF blend weights beyond the Dirichlet search from combo search.

Two modes (give exactly one of ``--runs`` or ``--input``):

1. **Triple** — deterministic simplex grid for exactly three run directories; prints a
   ``python -m taarifa.ensemble`` one-liner for the test blend.

2. **From top** — re-score rows from ``s01_top_combinations.json`` with a finer grid (3 models)
   or Dirichlet search (4+ models); optional second-submission suggestion from margin.

Usage (triple):
  python -m taarifa.ensemble.s02_refine_oof \\
    --runs experiments/runs/xgb experiments/runs/rf experiments/runs/ngb \\
    --step 0.005 \\
    --output experiments/ensembles/s02_refined_triple_oof.json

Usage (from s01_top_combinations.json):
  python -m taarifa.ensemble.s02_refine_oof \\
    --input experiments/ensembles/s01_top_combinations.json \\
    --top 10 --step 0.005 --samples 8000 \\
    --output experiments/ensembles/s02_refined_candidates.json
"""

from __future__ import annotations

import argparse
import json
import shlex
from pathlib import Path
from typing import Any

from taarifa.ensemble.oof_search import (
    dirichlet_refine_kn,
    grid_search_simplex_k3,
    load_oof_stack,
)


def run_triple(args: argparse.Namespace, repo: Path) -> None:
    runs = [
        (repo / r).resolve() if not r.is_absolute() else r.resolve() for r in args.runs
    ]
    labels_path = (repo / args.labels).resolve() if not args.labels.is_absolute() else args.labels.resolve()

    P, y_true, _, _ = load_oof_stack(runs, labels_path)
    best_score, best_w = grid_search_simplex_k3(P, y_true, float(args.step))
    sw = sum(best_w)
    best_w = [round(float(x) / sw, 6) for x in best_w]

    out = {
        "oof_classification_rate": best_score,
        "weights": best_w,
        "run_dirs": [str(d) for d in runs],
        "step": float(args.step),
    }
    out_path = (repo / args.output).resolve() if not args.output.is_absolute() else args.output.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"Best OOF classification rate (grid step={args.step}): {best_score:.8f}")
    print(f"Weights (same order as --runs): {best_w}")
    print(f"Wrote {out_path}")
    ws = " ".join(str(x) for x in best_w)
    run_paths = " ".join(shlex.quote(str(d)) for d in runs)
    print("\nBlend test predictions (copy from repo root; use three paths, not ...):")
    print(
        f"  python -m taarifa.ensemble --runs {run_paths} "
        f"--weights {ws} --output submission_ensemble.csv"
    )


def run_from_top(args: argparse.Namespace, repo: Path) -> None:
    in_path = (repo / args.input).resolve() if not args.input.is_absolute() else args.input.resolve()
    labels_path = (repo / args.labels).resolve() if not args.labels.is_absolute() else args.labels.resolve()

    data = json.loads(in_path.read_text(encoding="utf-8"))
    ranked: list[dict[str, Any]] = data.get("top_ranked") or []
    n_take = min(int(args.top), len(ranked))

    refined: list[dict[str, Any]] = []
    for i, row in enumerate(ranked[:n_take]):
        run_dirs = [Path(p) for p in row["run_dirs"]]
        k = len(run_dirs)
        P, y_true, _, _ = load_oof_stack(run_dirs, labels_path)
        if k == 3:
            score, w = grid_search_simplex_k3(P, y_true, float(args.step))
            method = f"grid_step={args.step}"
        else:
            score, w = dirichlet_refine_kn(
                P, y_true, n_samples=int(args.samples), seed=int(args.seed) + i
            )
            method = f"dirichlet_samples={args.samples} seed={int(args.seed) + i}"

        orig = float(row["oof_classification_rate"])
        refined.append(
            {
                "rank_index": i,
                "models": row["models"],
                "n_models": k,
                "oof_original_combo_search": orig,
                "oof_refined": score,
                "gain_vs_original": score - orig,
                "weights_refined": w,
                "run_dirs": [str(p) for p in run_dirs],
                "refinement_method": method,
            }
        )

    refined.sort(key=lambda x: x["oof_refined"], reverse=True)
    best = refined[0] if refined else None
    second = refined[1] if len(refined) > 1 else None
    margin = (
        best["oof_refined"] - second["oof_refined"]
        if best and second
        else None
    )
    suggest_second_submit = (
        second is not None
        and margin is not None
        and margin <= float(args.min_margin)
    )

    report = {
        "source_top_combinations": str(in_path),
        "labels": str(labels_path),
        "settings": {
            "step": float(args.step),
            "samples": int(args.samples),
            "seed": int(args.seed),
            "min_margin": float(args.min_margin),
        },
        "submit_primary_candidate": best,
        "submit_runner_up": second,
        "margin_best_minus_runner_up": margin,
        "suggest_second_submission_for_runner_up": suggest_second_submit,
        "note": "If margin <= min_margin, top two are close on OOF; runner-up may be worth a second slot. If margin is large, submit primary only.",
        "refined_ranked": refined,
    }

    out_path = (repo / args.output).resolve() if not args.output.is_absolute() else args.output.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Wrote {out_path}\n")
    if best:
        print(f"Best refined OOF: {best['oof_refined']:.8f}  models={'+'.join(best['models'])}")
        print(f"  gain vs s01 combo_search weights: {best['gain_vs_original']:+.8f}")
    if second:
        print(f"Second: {second['oof_refined']:.8f}  models={'+'.join(second['models'])}")
    if margin is not None:
        print(f"Margin (best - second): {margin:.8f}  (min_margin={args.min_margin})")
    print(f"Suggest 2nd submission for runner-up (margin <= min_margin): {suggest_second_submit}")


def main() -> None:
    p = argparse.ArgumentParser(
        description="Refine OOF weights: triple grid, or batch from s01_top_combinations.json."
    )
    mx = p.add_mutually_exclusive_group(required=True)
    mx.add_argument(
        "--runs",
        nargs=3,
        type=Path,
        metavar=("RUN_A", "RUN_B", "RUN_C"),
        help="Exactly three run directories (triple mode; order matches weights).",
    )
    mx.add_argument(
        "--input",
        type=Path,
        help="s01_top_combinations.json (from-top mode).",
    )
    p.add_argument(
        "--labels",
        type=Path,
        default=Path("data/TrainingSetLabels.csv"),
        help="Training labels CSV (id, status_group).",
    )
    p.add_argument(
        "--step",
        type=float,
        default=0.005,
        help="Grid step for 3-model subsets (triple mode and from-top).",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSON path (default: s02_refined_triple_oof.json or s02_refined_candidates.json by mode).",
    )
    p.add_argument(
        "--top",
        type=int,
        default=10,
        help="From-top mode: how many ranked rows from top_ranked to refine.",
    )
    p.add_argument(
        "--samples",
        type=int,
        default=8000,
        help="From-top mode: Dirichlet draws for 4+ model combos.",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="From-top mode: base seed for Dirichlet refinement.",
    )
    p.add_argument(
        "--min-margin",
        type=float,
        default=0.0003,
        help="From-top mode: suggest 2nd submit if best - second <= this.",
    )
    args = p.parse_args()
    repo = Path.cwd()

    if args.runs is not None:
        out = args.output or Path("experiments/ensembles/s02_refined_triple_oof.json")
        ns = argparse.Namespace(
            runs=args.runs,
            labels=args.labels,
            step=args.step,
            output=out,
        )
        run_triple(ns, repo)
    else:
        out = args.output or Path("experiments/ensembles/s02_refined_candidates.json")
        ns = argparse.Namespace(
            input=args.input,
            labels=args.labels,
            step=args.step,
            output=out,
            top=args.top,
            samples=args.samples,
            seed=args.seed,
            min_margin=args.min_margin,
        )
        run_from_top(ns, repo)


if __name__ == "__main__":
    main()
