"""Compare separated PFAS accumulation models under leave-one-paper-out validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from pfas_bioaccumulation.baseline import DEFAULT_FEATURES, _metrics, choose_features, prepare_rows


MODEL_NAMES = ("elastic_net", "random_forest", "gradient_boosting")


def tissue_group(value: str) -> str:
    text = str(value).strip().lower()
    has_root = "root" in text
    has_leaf = any(token in text for token in ("leaf", "leaves", "foliage", "needle"))
    has_shoot = any(token in text for token in ("shoot", "stem", "stalk"))
    if sum((has_root, has_leaf, has_shoot)) > 1:
        return "mixed"
    if has_root:
        return "root"
    if "fruit" in text:
        return "fruit"
    if has_leaf:
        return "leaf"
    if has_shoot:
        return "shoot"
    return "other"


def define_partitions(frame: pd.DataFrame) -> dict[str, dict]:
    work = frame.copy()
    work["Tissue_Group"] = work["Organ"].map(tissue_group)
    wet_dry = work["Numerator_Basis"].astype(str).str.lower().eq("plant wet substance")
    soil = work["Source_Medium"].isin(["soil", "rhizosphere soil"]) & ~wet_dry
    water = work["Source_Medium"].isin(["hydroponic solution", "groundwater"])
    partitions = {
        "soil_all_tissues": {
            "frame": work.loc[soil].copy(),
            "minimum_papers": 3,
            "minimum_rows": 30,
            "role": "primary",
        },
        "soil_leaf": {
            "frame": work.loc[soil & work["Tissue_Group"].eq("leaf")].copy(),
            "minimum_papers": 3,
            "minimum_rows": 20,
            "role": "primary tissue model",
        },
        "soil_root": {
            "frame": work.loc[soil & work["Tissue_Group"].eq("root")].copy(),
            "minimum_papers": 3,
            "minimum_rows": 20,
            "role": "insufficient-data tissue model",
        },
        "soil_shoot": {
            "frame": work.loc[soil & work["Tissue_Group"].eq("shoot")].copy(),
            "minimum_papers": 3,
            "minimum_rows": 20,
            "role": "insufficient-data tissue model",
        },
        "soil_fruit": {
            "frame": work.loc[soil & work["Tissue_Group"].eq("fruit")].copy(),
            "minimum_papers": 3,
            "minimum_rows": 20,
            "role": "insufficient-data tissue model",
        },
        "water_all_tissues": {
            "frame": work.loc[water].copy(),
            "minimum_papers": 2,
            "minimum_rows": 30,
            "role": "exploratory; only two papers",
        },
        "mixed_wet_dry_sensitivity": {
            "frame": work.loc[wet_dry].copy(),
            "minimum_papers": 3,
            "minimum_rows": 20,
            "role": "excluded pending basis conversion",
        },
    }
    return partitions


def make_candidate(frame: pd.DataFrame, features: list[str], name: str, seed: int) -> Pipeline:
    numeric = [column for column in features if pd.api.types.is_numeric_dtype(frame[column])]
    categorical = [column for column in features if column not in numeric]
    transforms = []
    if numeric:
        transforms.append((
            "numeric",
            Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]),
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
    if name == "elastic_net":
        estimator = ElasticNet(alpha=0.05, l1_ratio=0.2, max_iter=20000, random_state=seed)
    elif name == "random_forest":
        estimator = RandomForestRegressor(
            n_estimators=500, min_samples_leaf=2, max_features=0.7,
            random_state=seed, n_jobs=-1,
        )
    elif name == "gradient_boosting":
        estimator = HistGradientBoostingRegressor(
            learning_rate=0.05, max_iter=300, max_leaf_nodes=15,
            min_samples_leaf=10, l2_regularization=1.0, random_state=seed,
        )
    else:
        raise ValueError(f"Unknown model {name!r}")
    return Pipeline([("preprocess", preprocess), ("model", estimator)])


def lopo_candidate(frame: pd.DataFrame, features: list[str], name: str, seed: int) -> tuple[dict, pd.DataFrame]:
    groups = frame["Paper_ID"].astype(str).to_numpy()
    papers = np.unique(groups)
    y = frame["_target_log10"].to_numpy(dtype=float)
    prediction = np.full(len(frame), np.nan)
    fold_metrics = {}
    for fold, paper in enumerate(papers):
        test = np.flatnonzero(groups == paper)
        train = np.flatnonzero(groups != paper)
        fold_features = [
            column for column in features
            if frame.iloc[train][column].notna().any()
            and frame.iloc[train][column].astype(str).str.strip().ne("").any()
        ]
        model = make_candidate(frame.iloc[train], fold_features, name, seed + fold)
        model.fit(frame.iloc[train][fold_features], y[train])
        prediction[test] = model.predict(frame.iloc[test][fold_features])
        fold_metrics[paper] = {"n_rows": int(len(test)), **_metrics(y[test], prediction[test])}
    metrics = {
        **_metrics(y, prediction),
        "macro_paper_mae_log10": float(np.mean([x["mae_log10"] for x in fold_metrics.values()])),
        "folds": fold_metrics,
    }
    predictions = pd.DataFrame({
        "Obs_ID": frame["Obs_ID"].astype(str).to_numpy(),
        "Paper_ID": groups,
        "PFAS": frame["PFAS"].astype(str).to_numpy(),
        "observed_log10": y,
        "predicted_log10": prediction,
        "predicted_factor": np.power(10.0, prediction),
        "model": name,
    })
    return metrics, predictions


def run_comparison(frame: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    prepared, _ = prepare_rows(frame)
    partitions = define_partitions(prepared)
    summary_rows = []
    details = {}
    all_predictions = []
    for partition_name, config in partitions.items():
        subset = config["frame"]
        n_rows = len(subset)
        n_papers = subset["Paper_ID"].nunique()
        paper_counts = {str(k): int(v) for k, v in subset.groupby("Paper_ID").size().items()}
        ready = n_rows >= config["minimum_rows"] and n_papers >= config["minimum_papers"]
        details[partition_name] = {
            "status": "evaluated" if ready else "insufficient_data",
            "role": config["role"],
            "n_rows": int(n_rows),
            "n_papers": int(n_papers),
            "paper_counts": paper_counts,
            "minimum_rows": config["minimum_rows"],
            "minimum_papers": config["minimum_papers"],
            "models": {},
        }
        if not ready:
            summary_rows.append({
                "partition": partition_name, "model": "not_run", "status": "insufficient_data",
                "role": config["role"], "n_rows": n_rows, "n_papers": n_papers,
            })
            continue
        features = choose_features(subset, DEFAULT_FEATURES + ["Tissue_Group"])
        for model_name in MODEL_NAMES:
            metrics, predictions = lopo_candidate(subset, features, model_name, seed)
            details[partition_name]["models"][model_name] = metrics
            predictions.insert(0, "partition", partition_name)
            all_predictions.append(predictions)
            summary_rows.append({
                "partition": partition_name,
                "model": model_name,
                "status": "evaluated",
                "role": config["role"],
                "n_rows": n_rows,
                "n_papers": n_papers,
                "mae_log10": metrics["mae_log10"],
                "multiplicative_error": metrics["mae_multiplicative_factor"],
                "rmse_log10": metrics["rmse_log10"],
                "r2": metrics["r2"],
                "spearman": metrics["spearman"],
                "within_2x": metrics["within_2x_fraction"],
                "within_3x": metrics["within_3x_fraction"],
                "within_10x": metrics["within_10x_fraction"],
                "macro_paper_mae_log10": metrics["macro_paper_mae_log10"],
            })
    predictions = pd.concat(all_predictions, ignore_index=True) if all_predictions else pd.DataFrame()
    return pd.DataFrame(summary_rows), details, predictions


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    frame = pd.read_csv(args.input)
    summary, details, predictions = run_comparison(frame, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output_dir / "model_comparison.csv", index=False)
    predictions.to_csv(args.output_dir / "predictions.csv", index=False)
    (args.output_dir / "details.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

