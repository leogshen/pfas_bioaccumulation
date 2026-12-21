# PFAS plant bioaccumulation

CPU-first machine-learning baselines for predicting PFAS accumulation in plant tissues.
This is a separate project from the PFAS toxicity/MolFormer repository.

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
treatments or tissues from one study appearing in both training and test data. Because
whole papers are held out, the observed row fraction may differ slightly from exactly 20%.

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

python -m pfas_bioaccumulation.baseline \
  --input data/processed/accumulation_factors.csv \
  --output-dir outputs/direct_baseline \
  --test-size 0.20 \
  --seed 42
```

Run from the repository root with `PYTHONPATH=src`, or install the package in editable
mode with `python -m pip install -e .`.

Outputs include a data audit, test metrics, held-out predictions, split assignments, and
a final model fitted on all usable rows. The final model is for later inference; reported
performance always comes only from the held-out 20% group.

## Data recovery status

The initial source inventory includes the official ITRC Table 5-2 plant BCF/BAF workbook,
the existing project literature spreadsheet, and paper Supporting Information. Source
files are not committed until licensing and provenance fields are reviewed. The first
data-preparation step is to create a normalized table without silently treating ranges,
upper bounds, or digitized graph values as equivalent exact measurements.

