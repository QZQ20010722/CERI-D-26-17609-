# Results and figure index

[Overview](../README.md) · [Data and units](DATA.md) · [Commands](REPRODUCE.md)

## Tables

| Question | Results | Supporting material |
|---|---|---|
| Which models were selected? | [Table 1, training-only CV](../results/tables/table1_cv.csv) | [Fold metrics](../results/ml/CV_folds.csv), [search trials](../results/search/), [best parameters](../results/ml/Best_parameters.csv) |
| How did all 20 regressors perform on held-out rows? | [Table S2, test metrics](../results/tables/tableS2_test.csv) | [Per-row predictions](../results/ml/predictions/), [training and test summary](../results/ml/Table1_all20.csv) |
| Are the test targets consistent? | [MSE/(1 − R²) versus actual variance](../results/tables/test_variance.csv) | [Temperature checks](../results/analysis/Tx_check.csv), [error contributions](../results/analysis/R1_2_error_contribution.csv) |
| How close are L1 and L2 to measured values? | [Table 5, including E/ρ](../results/tables/table5_experiments.csv) | [Predicted temperatures and ratios](../results/ml/L1_L2_predictions.csv), [local test errors](../results/analysis/local_summary.csv) |
| How does the threshold change screening? | [Four thresholds](../results/tables/thresholds.csv) | [Rates by system](../results/analysis/ternary_rates.csv), [grid sensitivity](../results/analysis/grid_sensitivity.csv) |
| How many evaluations are required? | [GA and grid costs](../results/tables/ga_cost.csv) | [Run histories](../results/ga/history.csv), [grid counters](../results/ga/grid_calls.csv), [full grid](../results/ga/grid.csv) |

For the test variance check, the denominator is the number of test targets. The four Tx models yield 35,816.566 K². [Regression ANOVA](../results/analysis/R1_2_regression_ANOVA.csv) instead fits observations against predictions with a free intercept. Its residual sum of squares belongs to that auxiliary regression.

In Table 5, APE is 100 × |prediction − measurement| / measurement. The predicted specific modulus is the ratio of unrounded model outputs. The experimental SD conventions are detailed in [Data](DATA.md).

## Main figures

| Figure | Preview | Underlying data |
|---|---|---|
| 2 | [Oxide occurrence](figures/Fig02_occurrence.png) | [Counts](../results/analysis/Fig02_occurrence.csv) |
| 3 | [Property distributions](figures/Fig03_distribution.png) | [Histogram bins](../results/analysis/Fig03_histogram.csv) |
| 4 | [Predicted and measured properties](figures/Fig04_prediction.png) | [Subset checks](../results/analysis/scatter_check.csv) |
| 5 | [SHAP distributions](figures/Fig05_SHAP_beeswarm.png) and [rankings](figures/S09_SHAP_rank.png) | [Ranks](../results/shap/SHAP_rank.csv) and [SHAP values](../results/shap/) |
| 6 | [Trg and onset-based γ](figures/Fig06_Trg1511_gamma35.png) | [Distribution statistics](../results/analysis/Fig06_statistics.csv) |
| 7 | [Ternary maps at 0.60](figures/Fig07_060.png) | [Lattice counts and bounds](../results/analysis/Ternary_grid_summary.csv) |

In Figure 6, the 10th, 50th and 90th percentiles are 0.582, 0.657 and 0.726 for Trg (1,511 compositions) and 0.405, 0.443 and 0.507 for γ (35 compositions). The boxes span P10 to P90, the lines mark medians and the squares mark means. Whiskers end at the outermost observations within the 1.5 IQR fences based on Q1 and Q3. Side curves show scaled normal densities. The most frequent Trg value after rounding to two decimals is 0.69 (115 compositions). The cutoff of 0.63 in the four-threshold comparison remains a sensitivity point.

## Supplement and diagnostics

- [S2.1, four systems](figures/FigS2_1_060.png) · [S2.2, SAL at 0.50](figures/FigS2_2_SAL_050.png) · [S2.3, 0.58](figures/FigS2_3_058.png) · [S2.4, 0.62](figures/FigS2_4_062.png) · [Screening counts](../results/analysis/SI_summary.csv).
- [Shared oxide ranges](figures/S01_Oxide_intersection.png) use the four training datasets for density, E, Tg and Tl. [Learning curves](figures/S03_learning.png) cover all five modeled properties.
- [Local prediction errors](figures/S05_L1_L2_Original_fit.png) pool the 20 nearest test rows per property by the minimum Euclidean distance to L1 or L2 in 15-component mol% space. This uses the original fitted models for ρ, E, Tg and Tl. Group labels in the [details](../results/analysis/local_details.csv) describe 1 mol% single-linkage clusters. No grouped refit enters the plot.
- [Paired Trg errors](figures/S04_Trg_errors.png) evaluate predicted ratios. [Classification rates](figures/S06_threshold_errors.png) compare predicted screening outcomes with all 69 glass-formation labels. [Grid retention](figures/S10_GA_threshold.png) counts how many of 4,149 otherwise eligible grid points remain at each cutoff. These three denominators answer different questions.
- [GA versus grid](figures/GA_vs_grid.png) · [Variation across 20 seeds](figures/GA_seeds.png) · [Full summary](../results/ga/summary.csv).

The empirical 0.60 cutoff balances two error types in the pooled labels. The four thresholds have different trade-offs. A lower predicted Trg for a glass-forming composition is a potential screening miss. Without a measured Tl, the source of that difference cannot be isolated.
