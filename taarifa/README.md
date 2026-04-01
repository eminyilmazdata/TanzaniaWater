# `taarifa` package layout

| Folder | Purpose |
|--------|---------|
| **`training/`** | `s01_run_experiment` — train one model from a YAML config; writes `experiments/runs/<id>/`. |
| **`ensemble/`** | `s01_tune_combos` (search + optional top-N export), `s02_refine_oof` (triple grid or batch from `s01_top_combinations.json`), `s03_blend` via `python -m taarifa.ensemble`; plus `oof_search` helpers. Default JSON names under `experiments/ensembles/` use matching `s01_` / `s02_` / `s03_` prefixes. |
| **`plots/`** | Figures: `s01_pump_maps`, `s02_label_bars`, `s03_ensemble_importance`. |
| **`validation/`** | `s01_verify_submission` — CSV checks before upload. |
| **`models/`** | Model trainers + `sklearn_encoding`. |
| *(root)* | `data`, `features`, `reporting` — shared training data pipeline. |

**CLI examples**

```bash
python -m taarifa.training.s01_run_experiment --config configs/xgboost_baseline.yaml
python -m taarifa.ensemble --runs ... --weights ... --output submission_ensemble.csv
python -m taarifa.ensemble.s01_tune_combos --runs-yaml configs/ensemble_runs.yaml ...
python -m taarifa.plots.s01_pump_maps --data-dir data --submission submission_ensemble.csv
python -m taarifa.validation.s01_verify_submission --submission submission_ensemble.csv ...
```
