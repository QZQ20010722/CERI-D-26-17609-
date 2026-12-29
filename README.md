# Inverse design of high-specific-modulus oxide glasses

This repository contains the cleaned data, trained models and Python workflow used to predict glass properties and compare a constrained genetic algorithm (GA) with an exhaustive composition grid. It also includes the data behind the glass-formation screen and the L1/L2 experimental comparison.

**Version** [0.2.0-rc.2](VERSION) · **Environment** Python 3.12 · [Data provenance](docs/DATA.md) · [Figures and tables](docs/RESULTS.md) · [Reproduction guide](docs/REPRODUCE.md)

## Start with the reported results

| Property | Training rows | Test rows | Selected model | Mean five-fold R² | Test R² |
|---|---:|---:|---|---:|---:|
| Density, ρ (g/cm³) | 16,429 | 4,108 | GBM | 0.955 | 0.963 |
| Young’s modulus, E (GPa) | 4,417 | 1,105 | GBM | 0.875 | 0.892 |
| Glass transition, Tg (K) | 10,828 | 2,707 | XGB | 0.945 | 0.953 |
| Liquidus, Tl (K) | 11,416 | 2,854 | XGB | 0.963 | 0.967 |
| Crystallization onset, Tx (K) | 731 | 183 | GBM | 0.898 | 0.877 |

For each property we compared GBM, KNN, RF and XGB. We selected the lowest mean validation MSE across five training folds. We used seed 42 for the 80/20 split of each property table. The same training folds were used for hyperparameter search and model selection. An earlier model comparison had used the same test split, so the test scores are internal validation results.

[All 20 CV results](results/tables/table1_cv.csv) · [Test scores](results/tables/tableS2_test.csv) · [Optimized parameters](results/ml/parameters.json) · [Split assignments](data/Split_assignments.csv)

## Verify a checkout

Use a fresh Python 3.12 environment. Run these commands from the repository root. The first command uses only Python’s standard library.

```bash
python run.py integrity
python -m pip install -r requirements.txt
python run.py check
```

`check` verifies the cleaned tables, split and fold membership, 2,000 trial records, archived predictions, validation metrics and GA counters. It does not load serialized models. After establishing that the files are from a trusted source, run `python run.py verify` to recompute predictions with the five selected estimators. Only load trusted joblib files.

To regenerate outputs, work in a separate copy. These commands write results into that copy.

```bash
python run.py predict
python run.py tables
python run.py ga --workers 4
```

The [reproduction guide](docs/REPRODUCE.md) explains how to retrain all 20 models, rerun the search, regenerate figures and interpret the checks.

## Efficiency at matched design targets

The GA uses four models to predict E, ρ, Tg and Tl. It targets 95 GPa and 2.60 g/cm³, with a specific modulus of 36.54 MJ/kg within 1%. The glass-formation screen uses predicted Trg = Tg/Tl ≥ 0.60. Tx is used in the separate criterion comparison.

| Quantity | Exhaustive grid | Continuous GA, mean ± sample SD across 20 runs |
|---|---:|---:|
| Evaluations | 86,471 | 1,291.60 ± 498.46 |
| Distinct compositions | 86,471 | 570.20 ± 214.39 |
| Individual model calls | 345,884 | 5,166.40 ± 1,993.86 |

All 20 runs met the common targets. The GA used 1.49% of the grid’s model calls on average. The comparison measures evaluation cost. The two searches explore different sets of compositions.

![Evaluations, distinct compositions and individual calls for the continuous GA and exhaustive grid. Error bars show variation across GA seeds.](docs/figures/GA_vs_grid.png)

[Benchmark code](src/ga/benchmark.py) · [Per-seed results](results/ga/runs.csv) · [Grid summary](results/ga/grid_summary.csv) · [Experimental comparison](results/tables/table5_experiments.csv)

## Repository layout

```text
config/search_spaces/    Hyperopt parameter ranges
data/cleaned/            Five property-specific CSV files
data/provenance/         File hashes, target definitions and available ternary identifiers
data/reference/          Criterion data, ternary inputs and L1/L2 case data
docs/                    Methods, reproducibility guide and figure previews
models/                  Five selected estimators and four-model training limits
results/tables/          Six compact CSV tables for the paper and supplement
results/ml/              CV, final settings, test metrics and row-level predictions
results/search/          All trials and the winning settings for each model
results/analysis/        Learning curves, local errors, screening and validation
results/shap/            SHAP values, rankings and composition ranges
results/ga/              Grid, run histories, counters and summaries
src/                     Training, analysis and plotting scripts
src/ga/                  Genetic operators, benchmark, checks and figures
run.py                   Command-line entry point
```

## Data provenance and scope

We processed SciGlass CSV files supplied through GlassPy in Microsoft Excel. The original record identifiers were not retained in the five modeling tables. The reproducible workflow begins with the archived cleaned files. Each row is identified by the property and its zero-based position in the corresponding file. The separate ternary study retains its own source identifiers. See [data provenance and limitations](docs/DATA.md) for the cleaning rules, units and available metadata.

L1 and L2 are previously prepared experimental glasses assessed with the selected models. The GA files document the matched-bounds efficiency experiment. Separate fixed-length design and constraint-ablation runs are outside this release.

When citing these results, identify the associated study and the exact commit or release used. The [manifest](SHA256SUMS.txt) records the packaged file contents. No additional rights to third-party material are granted here.
