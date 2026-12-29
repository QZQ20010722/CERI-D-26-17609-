# Reproduction guide

[Overview](../README.md) · [Data and units](DATA.md) · [Results](RESULTS.md)

## Environment and first check

The reference environment used Python 3.12.16 on Windows. Exact analysis package versions are recorded in [requirements.txt](../requirements.txt). GlassPy and Excel were used upstream. The archived inputs are sufficient for the Python commands below.

From a fresh checkout, create an isolated environment. In PowerShell, use the following commands.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe run.py integrity
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py check
```

On macOS or Linux, use `python3.12 -m venv .venv` and substitute `.venv/bin/python` for the Windows executable. The commands below assume `python` is the interpreter in that environment. Keep Python assertions enabled. Use Times New Roman Bold to reproduce the reference figure geometry. Fonts are not bundled.

Run `integrity` before any regeneration. This compares every listed file with its archived digest. It detects changes to the snapshot and does not authenticate its origin. Use a working copy for regeneration. Only load serialized models from a trusted release.

## Commands

| Command | Work performed |
|---|---|
| `python run.py check` | Checks the split, trial and fold data, row-level predictions, selected file hashes, local errors, threshold counts, Table 5 arithmetic and GA logs without loading estimators. |
| `python run.py verify` | Also loads the five selected models and predicts every cleaned row. |
| `python run.py replay` | Reconstructs the 2,000 Hyperopt proposals using archived losses, skipping model fitting. |
| `python run.py predict` | Regenerates L1/L2 predictions, the pooled local error analysis, experimental comparison and compact tables. |
| `python run.py tables` | Generates six CSVs in `results/tables/` from the current outputs. |
| `python run.py screen` | Recomputes criterion statistics, test diagnostics, ternary grids, label rates and background screening. |
| `python run.py figures` | Draws the figures from archived data. Full-resolution output goes to `figures/`, with previews in `preview/` and `figures/ga/`. |
| `python run.py ga --workers 4` | Recomputes the full grid and 20 GA runs, checks the logs and updates the figures and threshold counts. |
| `python run.py learning` | Fits 125 learning-curve models at five training sizes across five folds and five properties. |
| `python run.py explain` | Recalculates the SHAP values and feature rankings for the five winners. |
| `python run.py fit --fresh` | Recomputes five folds for each of the 20 winning parameter sets, fits all 20 estimators, audits the results and refreshes GA limits. |
| `python run.py search --fresh` | Starts 100 evaluations per model–property pair and replaces the search records in this copy. |
| `python run.py rebuild --workers 4` | Runs downstream analyses, the benchmark, learning curves, SHAP, figures, tables and verification with fitted models. |

## Choose the scope

**Reproduce the archived results.** Run `verify` followed by `replay`. For new plots use `figures`. If the input data or models change, rerun the appropriate upstream steps first. The files under `docs/figures/` are fixed snapshots.

**Refit with the archived settings.** Use `fit --fresh` followed by `rebuild`. The public directory supplies the five selected model binaries. The other 15 estimators are regenerated during fitting. Training all forests requires substantially more memory and disk space than verifying the selected models.

**Restart optimization.** In a disposable copy, run the following sequence.

```bash
python run.py search --fresh
python run.py fit --fresh
python run.py rebuild --workers 4
```

Without `--fresh`, search resumes saved trials and skips completed groups. Fitting reuses saved folds and models when their companion files are present. The search uses Hyperopt annealing for XGB and TPE for GBM, RF and KNN. Each group starts at seed 42. The KNN search uses an exclusive upper bound for `hp.randint(1, 2)`, fixing p at 1. See [the search spaces](../config/search_spaces/).

Changing libraries or platforms can alter fitted values and later proposals. The checks intentionally test the archived selection and counts. If a new search changes a winner, review the downstream model names, assumptions and results before using that run. Byte-level integrity checks will also report regenerated files that differ from the release.

## GA stopping and counting

The continuous GA and fixed grid share the composition limits below. Inactive oxides are zero and the sum is 100 mol%.

| Oxide | SiO₂ | Al₂O₃ | Li₂O | MgO | CaO |
|---|---:|---:|---:|---:|---:|
| Minimum (mol%) | 40 | 0 | 0 | 0 | 0 |
| Maximum (mol%) | 65 | 20 | 5 | 20 | 10 |

The [benchmark](../src/ga/benchmark.py) evaluates each composition with four separate prediction calls. The penalty a sums the squared total component-range violations in mol% for each model’s training bounds. The other terms are

```text
b = 100 × max(0, 0.60 − Tg/Tl)
c = 100 if a > 0 or b > 0, otherwise 0
F = sqrt((E − 95)² + 900(ρ − 2.60)²) + a + b + c
```

A hit requires F < 1, a = 0, Tg/Tl ≥ 0.60 and |(E/ρ)/36.54 − 1| ≤ 0.01. The grid evaluates all 86,471 compositions once at 0.5 mol% spacing. It has no early stopping.

The GA uses one common population of 50 compositions generated with seed 2026. Operator seeds range from 42 to 61. Crossover and mutation outputs are checked against the bounds and invalid children are rejected until the population is full. Scored intermediate children and repeated compositions contribute to total evaluations. Distinct compositions use the five active oxide contents rounded to ten decimal places in mol%.

The best individual must meet the hit criteria and the relative change in the best F must remain below 1% for five consecutive generations. A run ends at generation 200 if this has not occurred. The [verification script](../src/ga/verify.py) checks the logged trajectory and call counts. Performance here is measured in model calls, independent of wall-clock time.
