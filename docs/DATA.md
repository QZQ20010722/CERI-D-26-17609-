# Data provenance and measurement conventions

[Overview](../README.md) · [Reproduction guide](REPRODUCE.md) · [Result index](RESULTS.md)

## Five property datasets

The study used SciGlass data supplied in CSV format through GlassPy. We processed the files in Microsoft Excel and assembled a separate table for each property. A composition may occur in more than one property table. The 54,778 rows across the five tables do not represent 54,778 distinct compositions.

| Code | Cleaned CSV | Target column | Unit | Rows |
|---|---|---|---|---:|
| Den | [GA Den1.csv](../data/cleaned/GA%20Den1.csv) | Density293K | g/cm³ | 20,537 |
| You | [GA You1.csv](../data/cleaned/GA%20You1.csv) | YoungModulus | GPa | 5,522 |
| Tg | [GA Tg1.csv](../data/cleaned/GA%20Tg1.csv) | Tg | K | 13,535 |
| Tl | [GA Tl1.csv](../data/cleaned/GA%20Tl1.csv) | Tl | K | 14,270 |
| Tx | [GA Tx1.csv](../data/cleaned/GA%20Tx1.csv) | Tx, crystallization onset | K | 914 |

The first 15 columns are oxide **mole fractions**, in this order.

```text
SiO2,B2O3,Al2O3,Li2O,Na2O,K2O,MgO,CaO,SrO,BaO,ZnO,Fe2O3,TiO2,Y2O3,La2O3
```

The input fractions are used as stored during model training. The GA grid and ternary maps report mol%. Divide their percentages by 100 before calling a regressor.

### Cleaning and traceability

The study describes four processing steps.

1. Retain composition sums of 0.999–1.001. Exclude missing, zero or negative targets.
2. Retain densities of 1–5 g/cm³ and Young’s moduli of 1–200 GPa.
3. For each temperature property, retain values between its first and 99th percentiles.
4. Combine repeated compositions for each property using the median target value.

The original SciGlass identifiers were not used for selection or carried through the Excel processing. The source snapshot, GlassPy version, original query settings, exact Excel formulas, duplicate matching precision and source-to-row mapping are unavailable. Historical selection and aggregation cannot be reconstructed uniquely from a median and a composition. This archive supports reproduction from the five cleaned CSVs onward. It includes no reconstructed record IDs.

[Property file metadata](../data/provenance/property_files.csv) gives each file’s SHA-256 digest. Preserve row order and decimal precision. In [split assignments](../data/Split_assignments.csv), the key is the pair `(prop, source_index)`. Index 0 denotes the first data row after the header in **that property’s cleaned file**. With a single header row, Excel row number = `source_index + 2`. These indices have no SciGlass identifier meaning.

Training rows use `set=train` and validation fold 1–5. Test rows use `set=test` and fold 0. Each property uses `train_test_split(test_size=0.2, random_state=42)`, followed by `KFold(5, shuffle=False)` on the training indices in their returned order. The code checks each membership against the archived assignments.

## Glass-formation criteria

- [Onset records](../data/reference/gamma_onset.csv) contain 35 joint observations for γ = Tx/(Tg + Tl) and Trg = Tg/Tl, with temperatures in kelvin. The γ threshold of 0.40 is specified independently of these observations.
- [Figure 6 composition data](../data/reference/Fig06_Trg1511.csv) contain 1,511 distinct compositions across the same 15 oxides. Of 1,674 input records, those with exactly matching oxide fractions were grouped. We took separate medians of Tg and Tl in each group, then divided the median Tg by the median Tl. Each composition contributes one value. The column `n_records` gives the number of source rows per composition. These records form a descriptive distribution separate from the 35 onset observations. Only the 35 common observations support the paired comparison.
- [Paired test observations](../results/analysis/paired_T_rg.csv) match 79 compositions exactly across the 15 input columns in the Tg and Tl test sets. Shared composition does not establish a shared specimen or batch. Bootstrap intervals in [paired_summary.csv](../results/analysis/paired_summary.csv) describe error statistics, using 20,000 resamples with seed 42. Two predicted ratios crossed the 0.60 threshold relative to the observed ratios.

## Ternary maps

SAC, SAM, SAL and SAY denote SiO₂–Al₂O₃ with CaO, MgO, Li₂O and Y₂O₃, respectively. The maps use two sources of observations.

**Experimental glass formation.** The [69 labeled observations](../data/reference/Ternary_69.csv) retain the SciGlass Next fields `Kod` and `RefIDs`. The [identifier list](../data/provenance/ternary_identifiers.csv) refers only to this ternary study. Codes may repeat across records. Label 1 indicates glass and labels 2 and 3 indicate non-glass. The primary comparison uses all 32 positives and 37 negatives. Five compositions overlap a temperature training set. The `nonoverlap` and `strict` sensitivity subsets retain 64 and 45 observations respectively. Preparation conditions are incomplete.

**Unlabeled background.** [Eligible compositions](../data/reference/ternary_eligible.csv) start with 5,477 rows having three positive oxide contents totaling 99.9–100.1 mol%. The original workbooks are excluded. [Export counts](../data/reference/export_counts.csv) supply the prefilter denominators. Only the three reported oxides are available for each system, so trace components cannot be excluded.

The script normalizes each background composition to 100 mol% and excludes matches within 0.10 mol% in every component of any Tg or Tl training row. It removes duplicates after rounding to eight decimal places and then excludes 50 of the remaining 3,001 compositions outside the common training bounds. The 2,951 plotted background points have no outcome labels and do not enter error rates.

The four ternary lattices have 81,204 nodes at 0.5 mol% spacing. The shared component limits of the two temperature training sets retain 67,308 nodes before prediction. An additional 423 boundary points are used only for plotting. Hatched regions lie outside these limits. The four-property interval plot uses separate intersections across E, ρ, Tg and Tl. Its minimum–maximum bounds include zero and P10–P90 intervals use positive contents. Marginal limits do not establish joint support.

## L1 and L2

The [two compositions](../data/reference/L1_L2_Table4.csv) each sum to 100.01 mol% at the reported precision. The primary calculations normalize each sum to 100 mol%. The [predictions](../results/ml/L1_L2_predictions.csv) also include the as-printed inputs for comparison.

The [measurement summary](../data/reference/measurement_summary.csv) describes one melt per composition. Density uses three specimens measured once each. Acoustic velocities were measured at three positions on one strip from the same melt. Raw velocity readings near 6.7 and 3.8 were interpreted as km/s and multiplied by 1,000 for m/s. This scale was inferred from dimensional consistency and remains subject to instrument-record confirmation. Density calculations used water at 20 °C, water density 0.9982065 g/cm³ and air density 0.0012 g/cm³.

For each pair of longitudinal and shear velocities in m/s, the specific modulus in MJ/kg is

```text
q = VT² (3 VL² − 4 VT²) / (VL² − VT²) / 10⁶
E [GPa] = mean(ρ [g/cm³]) × mean(q [MJ/kg])
sE = sqrt((mean(q) × sρ)² + (mean(ρ) × sq)²)
```

The reported SD of q describes three positions. The SD of E uses first-order propagation with zero covariance between ρ and q. Neither quantifies melt-to-melt variability. The public comparison uses summaries. Raw specimen records and source XRD images are excluded. Measured Tg is available without a replicate SD. Measured Tl and Trg are unavailable.
