# Modeling obstacles

## 1. Incompatible accumulation-factor definitions

The first pooled baseline combined BAF, BCF, RCF, SCF, and FCF observations across
different exposure media and concentration bases. Although these endpoints are related,
their numerical values are not automatically interchangeable.

Important incompatibilities include:

- soil-to-tissue versus water-to-tissue concentration ratios;
- plant dry weight / soil dry weight;
- plant wet weight / soil dry weight, as reported by Lechner and Knapp;
- hydroponic tissue dry weight / measured water concentration, as calculated from Wang;
- root, stem, leaf, fruit, and mixed vegetative compartments;
- reported single values, reported means, ranges, and calculated factors.

Adding endpoint and basis labels as categorical predictors did not solve this problem.
When a complete paper was held out, its measurement convention and experimental domain
could be absent from training. The random forest fit the pooled training data well but
performed worse than a median predictor on unseen papers. This is evidence of study-level
overfitting/domain shift, not evidence that the model lacks capacity.

## Decision

Do not treat every concentration ratio as one interchangeable response. Develop separate
baseline models for compatible endpoint families:

1. **Soil model:** plant tissue / soil concentration on matched dry-weight bases.
2. **Water model:** tissue dry-weight concentration / measured water concentration,
   retaining units such as L/kg dry weight.
3. **Mixed-basis sensitivity analysis:** wet-tissue / dry-soil values such as Lechner and
   Knapp must be converted using documented moisture information or analyzed separately.
4. **Translocation model:** tissue/tissue TF values remain a separate target and are not
   accumulation-factor labels.

Within each family, tissue type must remain explicit. Root, shoot/stem, leaf, fruit, and
mixed compartments should be modeled separately when there are enough independent papers;
otherwise tissue is retained as a contextual predictor and performance is reported by
tissue.

## Validation requirement

All model comparisons must retain leave-one-paper-out or another paper-grouped evaluation.
Random row splits are not acceptable because they place related treatments from the same
paper in both training and testing data.

Model complexity should increase only after a simple model beats the fold-specific median
baseline on unseen papers. More independent studies and better endpoint harmonization are
higher priorities than adding a neural network.

