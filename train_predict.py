"""
Backward-compatible entrypoint: runs the default YAML experiment.

Prefer: python -m taarifa.training.s01_run_experiment --config configs/catboost_baseline.yaml

Writes artifacts under experiments/runs/<run_id>/ and copies diagnostics to results/.
"""

from __future__ import annotations

from pathlib import Path

from taarifa.training.s01_run_experiment import run


def main() -> None:
    repo = Path(__file__).resolve().parent
    run(repo / "configs" / "catboost_baseline.yaml", copy_submission_to_root=True)


if __name__ == "__main__":
    main()
