# Experiments

CLI modules live under `taarifa/training/`, `taarifa/ensemble/`, `taarifa/plots/`, and `taarifa/validation/` (see `taarifa/README.md`). Commands use the `python -m taarifa.<subpackage>.<module>` form.

## Where artifacts live

| Location | Role |
|----------|------|
| **`experiments/runs/<timestamp>_<name>/`** | **Canonical** outputs for each training run: resolved config, `manifest.json`, `metrics.json`, `oof_proba.csv`, `test_proba.csv`, `submission.csv`, diagnostics. Use these paths in `ensemble_runs.yaml` and blends. |
| **`results/`** (repo root) | **Mirror of the most recent run only.** Every new `s01_run_experiment` overwrites `summary.txt`, confusion matrix, OOF predictions, etc. For history or reproducibility, rely on the timestamped folder under `experiments/runs/`, not `results/`. |
| **`experiments/champion.json`** | Optional **manual** note of your best single-model run (`best_run_dir` → a path under `experiments/runs/`). Not written by training code; compare `metrics.json` across runs and edit if you use this file. |
| **`experiments/ensembles/*.json`** | Ensemble pipeline outputs and hand-picked blend metadata — see table below. |

### `experiments/ensembles/` JSON files

You do **not** need to keep every file forever; regenerate when inputs change (new baselines, new `ensemble_runs.yaml`, different `top` slice).

| File | Produced by | Keep / regenerate |
|------|-------------|-------------------|
| **`s01_combo_search.json`** | `s01_tune_combos` (full search) | **Regenerate** when any path in `configs/ensemble_runs.yaml` changes or you want a new Dirichlet draw (`--samples`). Often large; `.gitignore` ignores it unless you force-add. |
| **`s01_top_combinations.json`** | `s01_tune_combos --export-top` or `--from-combo-search` | **Optional slice** of `s01_combo_search.json` for review and for `s02_refine_oof --input`. Drop if you only keep the full search JSON locally. |
| **`s02_refined_triple_oof.json`** | `s02_refine_oof --runs …` | **Regenerate** if the three run directories or `--step` change. |
| **`s02_refined_candidates.json`** | `s02_refine_oof --input s01_top_combinations.json` | **Regenerate** when `s01_top_combinations.json` or refinement settings change. |
| **`s03_chosen_blend.json`** | **Hand-edited** (weights + `runs_order` + optional CLI line) | Your **submission recipe** / leaderboard notes — pairs conceptually with `s03_blend`. |

**Rerun ensemble steps only when** you change which runs participate, the YAML map, or you want fresher random search (`s01_combo_search.json`) / finer refinement (`s02`).

## Train one model

From the repo root:

**CatBoost**

```bash
python -m taarifa.training.s01_run_experiment --config configs/catboost_baseline.yaml
```

**LightGBM** (same features / OOF contract as CatBoost)

```bash
python -m taarifa.training.s01_run_experiment --config configs/lightgbm_baseline.yaml
```

**XGBoost** (same contract; model saved as `model/final_xgb.json`)

```bash
python -m taarifa.training.s01_run_experiment --config configs/xgboost_baseline.yaml
```

**RandomForest** (categoricals ordinal-encoded per CV fold; `model/final_rf.joblib`)

```bash
python -m taarifa.training.s01_run_experiment --config configs/rf_baseline.yaml
```

**ExtraTrees** (same encoding as RF; `model/final_et.joblib`)

```bash
python -m taarifa.training.s01_run_experiment --config configs/extra_trees_baseline.yaml
```

**NGBoost** (`k_categorical`; `model/final_ngb.joblib`)

```bash
python -m taarifa.training.s01_run_experiment --config configs/ngboost_baseline.yaml
```

Or the default CatBoost config:

```bash
python -m taarifa.training.s01_run_experiment --config configs/catboost_baseline.yaml
```

Each run creates `experiments/runs/<timestamp>_<experiment_name>/` with:

- `config.resolved.yaml` — full merged config
- `manifest.json` — metrics, `class_names`, `proba_*` column order, optional git commit
- `metrics.json` — OOF classification rate
- `oof_proba.csv` / `test_proba.csv` — per-class probabilities (`proba_0` … aligned with `class_names`)
- `submission.csv` — argmax of test probabilities
- `model/final.cbm` (CatBoost), `model/final_lgbm.txt` (LightGBM), `model/final_xgb.json` (XGBoost), `model/final_rf.joblib` (RandomForest), `model/final_et.joblib` (ExtraTrees), or `model/final_ngb.joblib` (NGBoost) — large artifacts gitignored by default

Diagnostics (`summary.txt`, confusion matrix, etc.) are also copied to `results/`.

**Label order:** trainers use `sklearn.preprocessing.LabelEncoder` fit on the full training `status_group`, so `class_names` in `manifest.json` match across runs if the training labels are unchanged. That lets you ensemble all supported models without relabeling.

## Ensemble several runs

After you have two or more run directories with the same `class_names`:

```bash
python -m taarifa.ensemble \
  --runs experiments/runs/run_a experiments/runs/run_b \
  --weights 0.5 0.5 \
  --output submission_ensemble.csv
```

Equal weights if you omit `--weights`. For three models, pass three paths and three weights.

## Search all subset combinations (six models)

After you have one completed run per model family, set the six paths in `configs/ensemble_runs.yaml` (one key per model family). Every non-empty subset of the six models is evaluated: pairs use a weight grid; triples and larger use Dirichlet search (see `--samples`).

```bash
python -m taarifa.ensemble.s01_tune_combos \
  --runs-yaml configs/ensemble_runs.yaml \
  --labels data/TrainingSetLabels.csv \
  --output experiments/ensembles/s01_combo_search.json
```

The JSON report includes `run_paths_by_model`, a full `ranked` list, and a `best` entry. Each ranked row has `ensemble_cli.runs` and `ensemble_cli.weights` ready to pass to `python -m taarifa.ensemble` for a test-set submission blend. Increase `--samples` for a more thorough Dirichlet search on triples and larger subsets.

Optional: write a slim **top-N** file in the same invocation:

```bash
python -m taarifa.ensemble.s01_tune_combos \
  --runs-yaml configs/ensemble_runs.yaml \
  --labels data/TrainingSetLabels.csv \
  --output experiments/ensembles/s01_combo_search.json \
  --export-top experiments/ensembles/s01_top_combinations.json \
  --export-top-n 30
```

Or export from an existing full report without re-running search:

```bash
python -m taarifa.ensemble.s01_tune_combos \
  --from-combo-search experiments/ensembles/s01_combo_search.json \
  --export-top experiments/ensembles/s01_top_combinations.json \
  --export-top-n 30
```

## Hyperparameter variants (XGBoost, RF, NGBoost)

Each run still uses `python -m taarifa.training.s01_run_experiment --config ...` and writes under `experiments/runs/<timestamp>_<experiment_name>/` like any other experiment (resolved config, manifest, OOF/test proba, submission).

Example variant configs (tweak copies or add your own):

| Config | Intent |
|--------|--------|
| `configs/xgboost_lowlr.yaml` | Lower LR, more trees |
| `configs/xgboost_deeper_reg.yaml` | Deeper trees + stronger regularization |
| `configs/rf_more_trees.yaml` | More trees |
| `configs/rf_log2_features.yaml` | `max_features: log2` instead of `sqrt` |
| `configs/ngboost_lowlr.yaml` | Lower LR, longer schedule |
| `configs/ngboost_more_rounds.yaml` | Higher `n_estimators` cap |

```bash
python -m taarifa.training.s01_run_experiment --config configs/xgboost_lowlr.yaml
python -m taarifa.training.s01_run_experiment --config configs/rf_more_trees.yaml
python -m taarifa.training.s01_run_experiment --config configs/ngboost_lowlr.yaml
```

**Better ensemble after variants:** `taarifa.ensemble.s01_tune_combos` still needs **one path per model key** in `ensemble_runs.yaml` (six keys). Keep baseline paths for CatBoost, LightGBM, and ExtraTrees if you are only varying XGBoost / RF / NGBoost; set `xgboost`, `random_forest`, and `ngboost` to the **run directories** you want in that search (e.g. your new `*_lowlr` runs). Re-run combo search and export `s01_top_combinations.json` as above.

## Before submitting (two-slot discipline)

**Validate a CSV** (columns, label strings, row count, ids vs `test_proba.csv`):

```bash
python -m taarifa.validation.s01_verify_submission \
  --submission submission_ensemble.csv \
  --reference-run experiments/runs/20260401_101146_xgboost_baseline \
  --test-proba-run experiments/runs/20260401_101146_xgboost_baseline \
  --expected-rows 14850
```

**Refine OOF weights** (`s02_refine_oof`): deterministic simplex grid for one triple, or batch refinement over rows in `s01_top_combinations.json`.

Three runs only (prints a `taarifa.ensemble` command for test blend):

```bash
python -m taarifa.ensemble.s02_refine_oof \
  --runs experiments/runs/<xgb> experiments/runs/<rf> experiments/runs/<ngb> \
  --step 0.005 \
  --output experiments/ensembles/s02_refined_triple_oof.json
```

Top rows from `s01_top_combinations.json` (grid for triples, Dirichlet for 4+ models):

```bash
python -m taarifa.ensemble.s02_refine_oof \
  --input experiments/ensembles/s01_top_combinations.json \
  --top 10 \
  --step 0.005 \
  --output experiments/ensembles/s02_refined_candidates.json
```

Use `s02_refined_candidates.json` for `submit_primary_candidate`, optional runner-up when `margin_best_minus_runner_up` is small (see `suggest_second_submission_for_runner_up`).

## Champion tracking

See **`experiments/champion.json`** in the table above: set `best_run_dir` to the winning **single-model** run (highest `oof_classification_rate` in that run’s `metrics.json`), or leave `null` if you only care about ensembles.
