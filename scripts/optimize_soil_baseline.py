"""Tune a strong soil-only tabular benchmark with nested paper-grouped validation.

The outer loop estimates performance on an unseen paper.  Every choice of feature set,
algorithm, and hyperparameter is made only from the remaining papers in an inner
leave-one-paper-out loop.  This is intentionally slower than the first-pass comparison,
but avoids selecting a model on the papers later used to report its performance.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from catboost import CatBoostRegressor
except ImportError:  # CatBoost is an optional, CPU-capable benchmark dependency.
    CatBoostRegressor = None

from pfas_bioaccumulation.baseline import DEFAULT_FEATURES, _metrics, choose_features, prepare_rows
try:
    from scripts.compare_separated_models import define_partitions
except ModuleNotFoundError:  # Direct execution places scripts/ rather than repo root on sys.path.
    from compare_separated_models import define_partitions


CHEMISTRY_FEATURES = [
    "PFAS_Class", "MolecularWeight", "XLogP", "TPSA", "HBondDonorCount",
    "HBondAcceptorCount", "RotatableBondCount", "HeavyAtomCount", "Charge",
    "Total_Carbon_Count", "Fluorine_Count",
]
CONTEXT_FEATURES = [
    "Endpoint_Type", "Source_Medium", "Numerator_Basis", "Denominator_Basis",
    "Reported_Term", "Value_Type", "Tissue_Group", "Organ", "Edible",
    "Plant_Species", "Plant_Family", "Crop_Type", "Exposure_Source",
    "Input_Pathway", "Applied_Conc", "Exposure_Duration", "Soil_Texture",
    "Sand_pct", "Silt_pct", "Clay_pct", "SOC_pct", "SOM_pct", "Soil_pH",
    "CEC", "Moisture_WHC", "Amendment", "Treatment", "Harvest", "Condition",
]


@dataclass(frozen=True)
class Candidate:
    model: str
    feature_set: str
    parameters: dict


def candidate_grid() -> list[Candidate]:
    """Small, auditable CPU grid suitable for the current low-n dataset."""
    candidates: list[Candidate] = []
    feature_sets = ("descriptors", "descriptors_context", "identity_context")
    for feature_set in feature_sets:
        for alpha in (0.1, 1.0, 10.0, 100.0):
            candidates.append(Candidate("ridge", feature_set, {"alpha": alpha}))
        for alpha, l1_ratio in ((0.005, 0.1), (0.02, 0.2), (0.05, 0.5), (0.2, 0.2)):
            candidates.append(Candidate(
                "elastic_net", feature_set, {"alpha": alpha, "l1_ratio": l1_ratio}
            ))
    for feature_set in ("descriptors_context", "identity_context"):
        for leaf, max_features in ((1, 0.5), (2, 0.7), (4, 1.0)):
            parameters = {"min_samples_leaf": leaf, "max_features": max_features}
            candidates.append(Candidate("random_forest", feature_set, parameters))
            candidates.append(Candidate("extra_trees", feature_set, parameters))
        for leaf, l2 in ((5, 0.1), (10, 1.0), (20, 5.0)):
            candidates.append(Candidate(
                "hist_gradient_boosting", feature_set,
                {"min_samples_leaf": leaf, "l2_regularization": l2},
            ))
        if CatBoostRegressor is not None:
            for depth, l2 in ((3, 3.0), (4, 10.0), (6, 10.0)):
                candidates.append(Candidate(
                    "catboost", feature_set, {"depth": depth, "l2_leaf_reg": l2}
                ))
    return candidates


def features_for(frame: pd.DataFrame, name: str) -> list[str]:
    if name == "descriptors":
        requested = CHEMISTRY_FEATURES
    elif name == "descriptors_context":
        requested = CHEMISTRY_FEATURES + CONTEXT_FEATURES
    elif name == "identity_context":
        requested = ["PFAS"] + CHEMISTRY_FEATURES + CONTEXT_FEATURES
    else:
        raise ValueError(f"Unknown feature set {name!r}")
    return choose_features(frame, requested)


def make_model(frame: pd.DataFrame, candidate: Candidate, seed: int) -> tuple[Pipeline, list[str]]:
    features = features_for(frame, candidate.feature_set)
    numeric = [column for column in features if pd.api.types.is_numeric_dtype(frame[column])]
    categorical = [column for column in features if column not in numeric]
    transforms = []
    if numeric:
        transforms.append((
            "numeric",
            Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
            numeric,
        ))
    if categorical:
        transforms.append((
            "categorical",
            Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            categorical,
        ))
    preprocess = ColumnTransformer(transforms, remainder="drop")
    p = candidate.parameters
    if candidate.model == "ridge":
        estimator = Ridge(alpha=p["alpha"])
    elif candidate.model == "elastic_net":
        estimator = ElasticNet(
            alpha=p["alpha"], l1_ratio=p["l1_ratio"], max_iter=30000,
            random_state=seed,
        )
    elif candidate.model == "random_forest":
        estimator = RandomForestRegressor(
            n_estimators=600, min_samples_leaf=p["min_samples_leaf"],
            max_features=p["max_features"], random_state=seed, n_jobs=-1,
        )
    elif candidate.model == "extra_trees":
        estimator = ExtraTreesRegressor(
            n_estimators=600, min_samples_leaf=p["min_samples_leaf"],
            max_features=p["max_features"], random_state=seed, n_jobs=-1,
        )
    elif candidate.model == "hist_gradient_boosting":
        estimator = HistGradientBoostingRegressor(
            learning_rate=0.05, max_iter=400, max_leaf_nodes=15,
            min_samples_leaf=p["min_samples_leaf"],
            l2_regularization=p["l2_regularization"], random_state=seed,
        )
    elif candidate.model == "catboost":
        if CatBoostRegressor is None:
            raise RuntimeError("Install the optional 'boost' dependency to run CatBoost.")
        estimator = CatBoostRegressor(
            iterations=500, depth=p["depth"], learning_rate=0.03,
            l2_leaf_reg=p["l2_leaf_reg"], loss_function="RMSE",
            random_seed=seed, verbose=False, allow_writing_files=False,
            thread_count=-1,
        )
    else:
        raise ValueError(f"Unknown model {candidate.model!r}")
    return Pipeline([("preprocess", preprocess), ("model", estimator)]), features


def inner_score(frame: pd.DataFrame, candidate: Candidate, seed: int) -> float:
    """Macro-paper MAE on the inner training papers."""
    groups = frame["Paper_ID"].astype(str).to_numpy()
    y = frame["_target_log10"].to_numpy(float)
    fold_mae = []
    for fold, paper in enumerate(np.unique(groups)):
        train = np.flatnonzero(groups != paper)
        valid = np.flatnonzero(groups == paper)
        model, features = make_model(frame.iloc[train], candidate, seed + fold)
        model.fit(frame.iloc[train][features], y[train])
        prediction = model.predict(frame.iloc[valid][features])
        fold_mae.append(float(np.mean(np.abs(y[valid] - prediction))))
    return float(np.mean(fold_mae))


def nested_lopo(frame: pd.DataFrame, seed: int) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    groups = frame["Paper_ID"].astype(str).to_numpy()
    papers = np.unique(groups)
    if len(papers) < 4:
        raise ValueError("Nested paper validation requires at least four independent papers.")
    y = frame["_target_log10"].to_numpy(float)
    prediction = np.full(len(frame), np.nan)
    selections = []
    grid = candidate_grid()
    for outer_fold, paper in enumerate(papers):
        train = np.flatnonzero(groups != paper)
        test = np.flatnonzero(groups == paper)
        training_frame = frame.iloc[train]
        scored = [
            (inner_score(training_frame, candidate, seed + 1000 * outer_fold), index, candidate)
            for index, candidate in enumerate(grid)
        ]
        best_score, _, best = min(scored, key=lambda item: (item[0], item[1]))
        model, features = make_model(training_frame, best, seed + outer_fold)
        model.fit(training_frame[features], y[train])
        prediction[test] = model.predict(frame.iloc[test][features])
        selections.append({
            "held_out_paper": paper,
            "n_train_rows": int(len(train)),
            "n_test_rows": int(len(test)),
            "inner_macro_paper_mae_log10": best_score,
            **asdict(best),
            "features": features,
        })
    fold_metrics = {
        paper: {"n_rows": int(np.sum(groups == paper)), **_metrics(y[groups == paper], prediction[groups == paper])}
        for paper in papers
    }
    metrics = {
        **_metrics(y, prediction),
        "macro_paper_mae_log10": float(np.mean([v["mae_log10"] for v in fold_metrics.values()])),
        "n_rows": int(len(frame)),
        "n_papers": int(len(papers)),
        "evaluation": "nested leave-one-paper-out",
        "selection_metric": "inner macro-paper MAE on log10 target",
        "folds": fold_metrics,
    }
    predictions = pd.DataFrame({
        "Obs_ID": frame["Obs_ID"].astype(str).to_numpy(),
        "Paper_ID": groups,
        "PFAS": frame["PFAS"].astype(str).to_numpy(),
        "observed_log10": y,
        "predicted_log10": prediction,
        "predicted_factor": np.power(10.0, prediction),
    })
    return metrics, predictions, pd.DataFrame(selections)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepared, audit = prepare_rows(pd.read_csv(args.input))
    soil = define_partitions(prepared)["soil_all_tissues"]["frame"].copy()
    metrics, predictions, selections = nested_lopo(soil, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (args.output_dir / "audit.json").write_text(json.dumps({
        **audit, "soil_rows": int(len(soil)), "soil_papers": int(soil["Paper_ID"].nunique()),
        "candidate_count": len(candidate_grid()),
    }, indent=2), encoding="utf-8")
    predictions.to_csv(args.output_dir / "predictions.csv", index=False)
    selections.to_csv(args.output_dir / "outer_fold_selections.csv", index=False)
    print(json.dumps(metrics, indent=2))
    print("\nOuter-fold selections:\n" + selections.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
