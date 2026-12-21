# PFAS plant bioaccumulation

CPU-first machine-learning baselines for predicting PFAS accumulation in plant tissues.
This is a separate project from the PFAS toxicity/MolFormer repository.

Known scientific and validation limitations are tracked in **[OBSTACLES.md](OBSTACLES.md)**.
The current priority is separating incompatible soil-, water-, and mixed-basis endpoints
before increasing model complexity.

## Initial modeling target

The normalized response is `log10(Accumulation_Factor)`. Compatible reported endpoints
include BAF, BCF, RCF, SCF, and FCF when they compare a plant tissue concentration with an
environmental-medium concentration. The row must retain the reported endpoint, source
medium, tissue, numerator/denominator basis, and data-quality metadata.

Ordinary translocation factor (for example, shoot/root) is not pooled into this target.
It can later be modeled as a separate endpoint or used as an auxiliary variable.

## Baseline

`src/pfas_bioaccumulation/baseline.py` implements:

- median imputation for numeric features;
- most-frequent imputation and one-hot encoding for categorical features;
- random-forest regression on `log10(Accumulation_Factor)`;
- an 80/20 holdout grouped by `Paper_ID`;
- a training-set median null model;
- MAE, RMSE, R-squared, and Spearman correlation on the untouched test set.

The model runs on CPU and does not require CUDA. Grouping by paper prevents repeated
treatments or tissues from one study appearing in both training and test data. The
splitter chooses the combination of whole papers whose combined rows are closest to 20%,
so the observed fraction may still differ when papers are large or uneven.

## Required columns

At minimum, a training CSV or Excel sheet needs:

| Column | Meaning |
|---|---|
| `Obs_ID` | Stable observation identifier |
| `Paper_ID` | Literature-study identifier used for splitting |
| `PFAS` | Curated PFAS identity |
| `Accumulation_Factor` | Positive numeric response |
| `Endpoint_Type` | BAF, BCF, RCF, SCF, or FCF |
| `Organ` | Plant tissue |
| `Source_Medium` | Soil, sediment, water, or nutrient solution |

Recommended metadata include PFAS class and carbon count; plant species/family; soil or
water properties; exposure concentration and duration; dry/wet-weight bases; and whether
the value is reported, calculated, range-derived, or graph-digitized.

## Run

```bash
python -m pip install -r requirements.txt

python scripts/prepare_itrc.py \
  --input /path/to/ITRC_Table5-2_Plants_BCF_BAF_Apr2020.xlsx \
  --output data/processed/accumulation_factors.csv

python -m pfas_bioaccumulation.baseline \
  --input data/processed/accumulation_factors.csv \
  --output-dir outputs/direct_baseline \
  --test-size 0.20 \
  --seed 42
```

To compare compatible soil and water subsets using Elastic Net, Random Forest, and
gradient boosting under leave-one-paper-out validation:

```bash
python scripts/compare_separated_models.py \
  --input data/processed/combined_accumulation_factors.csv \
  --output-dir outputs/separated_models \
  --seed 42
```

The comparison enforces minimum independent-paper and row counts. Soil root, shoot, or
fruit models are not reported as validated results when their observations come from too
few papers. Numerical outputs remain local when they depend on the private literature
Sheet.

To obtain the strongest leakage-controlled soil benchmark, run nested paper-grouped
tuning. The outer loop holds out one entire paper for reporting; the inner loop selects
among Ridge, Elastic Net, Random Forest, Extra Trees, histogram gradient boosting, and
optional CPU CatBoost,
including descriptor-only and context/identity feature sets. Thus neither the algorithm,
features, nor hyperparameters are selected using the reported test paper.

```bash
python -m pip install -e ".[boost]"

python scripts/optimize_soil_baseline.py \
  --input data/processed/combined_accumulation_factors.csv \
  --output-dir outputs/optimized_soil_baseline \
  --seed 42
```

This nested result is the benchmark to freeze before evaluating MolFormer. MolFormer
must use the same normalized target, rows, and outer paper folds. A descriptor-only track
is retained alongside PFAS-identity models so later work can distinguish chemical
representation gains from memorizing compound names.

Run from the repository root with `PYTHONPATH=src`, or install the package in editable
mode with `python -m pip install -e .`.

Outputs include a data audit, test metrics, held-out predictions, split assignments, and
a final model fitted on all usable rows. The final model is for later inference; reported
performance always comes only from the held-out 20% group.

For the expanded leave-one-paper-out evaluation:

```bash
python scripts/fetch_pubchem_descriptors.py \
  --output data/chemical_descriptors_pubchem.csv

python scripts/build_combined_dataset.py \
  --itrc /path/to/ITRC_Table5-2_Plants_BCF_BAF_Apr2020.xlsx \
  --sheet-extract /path/to/local/literature_sheet_exact.csv \
  --descriptors data/chemical_descriptors_pubchem.csv \
  --output data/processed/combined_accumulation_factors.csv

python -m pfas_bioaccumulation.baseline \
  --input data/processed/combined_accumulation_factors.csv \
  --output-dir outputs/combined_lopo \
  --evaluation leave-one-paper-out \
  --seed 42
```

## Data recovery status

The initial source inventory includes the official ITRC Table 5-2 plant BCF/BAF workbook,
the existing project literature spreadsheet, and paper Supporting Information. Source
files are not committed until licensing and provenance fields are reviewed. The first
data-preparation step is to create a normalized table without silently treating ranges,
upper bounds, or digitized graph values as equivalent exact measurements.

## First ITRC pilot result

The seed-42 paper-grouped run is recorded in `results/itrc_seed42_metrics.json`. The split
used 184 training rows from five papers and 53 test rows from the held-out Zhang 2015
paper (77.6/22.4 by row, the closest whole-paper split to 80/20). The random forest did
not beat the training-median predictor. This negative result is evidence that paper-level
protocol differences and missing study context currently dominate the small dataset; it
is not evidence that the held-out test set should be folded back into training.

## Expanded leave-one-paper-out workflow

The combined workflow adds exact local literature-Sheet observations and Wang
tissue/water factors to the ITRC data. Chemical inputs use PubChem SMILES and
physicochemical descriptors rather than the known-inaccurate molecular metadata in the
ITRC workbook.

The exact Google Sheet extraction and combined row-level dataset are intentionally kept
local and ignored by Git. They should only be published after an explicit data-sharing
decision. Expanded metrics and row-level predictions are also kept local because they are
derived partly from that Sheet. The public repository contains the preparation and
evaluation code, public-source descriptors, and tests.

Log10 errors are multiplicative: 0.301 is 2-fold, 0.477 is 3-fold, and 1.0 is 10-fold.
The expanded pilot is therefore not accurate enough for scientific prediction yet.

