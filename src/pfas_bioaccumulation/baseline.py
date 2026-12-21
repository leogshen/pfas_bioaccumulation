"""CPU tabular baseline for compatible PFAS plant accumulation factors."""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


COMPATIBLE_ENDPOINTS = ("BAF", "BCF", "RCF", "SCF", "FCF")

DEFAULT_FEATURES = [
    "PFAS", "PFAS_Class", "Func_Group", "Chain", "MolecularWeight",
    "XLogP", "TPSA", "HBondDonorCount", "HBondAcceptorCount", "RotatableBondCount",
    "HeavyAtomCount", "Charge", "Total_Carbon_Count", "Fluorine_Count",
    "Endpoint_Type", "Source_Medium", "Numerator_Basis", "Denominator_Basis",
    "Reported_Term", "Target_Unit", "Value_Type", "Plant_Species", "Plant_Family",
    "Organ", "Edible", "Crop_Type",
    "Exposure_Source", "Input_Pathway", "Applied_Conc", "Exposure_Duration",
    "Water_Source", "Water_Conc", "Water_pH", "DOC_DOM", "Salinity",
    "Soil_Texture", "Sand_pct", "Silt_pct", "Clay_pct", "SOC_pct", "SOM_pct",
    "Soil_pH", "CEC", "Moisture_WHC", "Amendment", "Soil_Conc", "Treatment",
    "Harvest", "Condition",
]

FORBIDDEN_FEATURES = {
    "Accumulation_Factor", "BAF", "BAF_BCF", "BCF", "RCF", "SCF", "FCF", "TF",
    "Soil_Plant_TF", "Tissue_Conc", "Obs_ID", "Paper_ID", "Experiment_ID", "Group_ID",
    "Notes", "Source", "Reference", "Ref", "Repo", "Hypothesis", "Gaps",
}


def load_table(path: str | Path, sheet: str) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() in {".xlsx", ".xlsm", ".xls"}:
        return pd.read_excel(path, sheet_name=sheet)
    raise ValueError(f"Unsupported input {path.suffix!r}; use CSV or Excel.")


def _not_blank(series: pd.Series) -> pd.Series:
    return series.notna() & series.astype(str).str.strip().ne("")


def prepare_rows(
    frame: pd.DataFrame,
    target_column: str = "Accumulation_Factor",
    endpoint_column: str = "Endpoint_Type",
    allowed_endpoints: tuple[str, ...] = COMPATIBLE_ENDPOINTS,
) -> tuple[pd.DataFrame, dict]:
    required = {"Paper_ID", target_column, endpoint_column}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    work = frame.copy()
    endpoint = work[endpoint_column].astype(str).str.strip().str.upper()
    allowed = {value.upper() for value in allowed_endpoints}
    compatible = endpoint.isin(allowed)
    numeric = pd.to_numeric(work[target_column], errors="coerce")
    valid = compatible & numeric.gt(0) & _not_blank(work["Paper_ID"])

    audit = {
        "input_rows": int(len(work)),
        "allowed_endpoints": sorted(allowed),
        "endpoint_counts": {
            str(key): int(value) for key, value in endpoint.value_counts(dropna=False).items()
        },
        "excluded_incompatible_endpoint": int((~compatible).sum()),
        "excluded_nonnumeric_or_missing_target": int(numeric.isna().sum()),
        "excluded_nonpositive_target": int((numeric.notna() & numeric.le(0)).sum()),
        "excluded_missing_paper_id": int((~_not_blank(work["Paper_ID"])).sum()),
    }

    work = work.loc[valid].copy()
    work["_target_native"] = numeric.loc[valid].astype(float)
    work["_target_log10"] = np.log10(work["_target_native"])
    audit.update({
        "usable_rows": int(len(work)),
        "unique_papers": int(work["Paper_ID"].nunique()),
        "unique_pfas": int(work["PFAS"].nunique()) if "PFAS" in work else 0,
        "unique_tissues": int(work["Organ"].nunique()) if "Organ" in work else 0,
    })
    return work, audit


def choose_features(frame: pd.DataFrame, requested: list[str] | None = None) -> list[str]:
    candidates = requested if requested is not None else DEFAULT_FEATURES
    forbidden = sorted(set(candidates) & FORBIDDEN_FEATURES)
    if forbidden:
        raise ValueError(f"Target/leakage columns cannot be predictors: {forbidden}")
    selected = [name for name in candidates if name in frame and _not_blank(frame[name]).any()]
    if not selected:
        raise ValueError("No usable predictor columns were found.")
    return selected


def make_model(frame: pd.DataFrame, features: list[str], seed: int) -> Pipeline:
    numeric = [name for name in features if pd.api.types.is_numeric_dtype(frame[name])]
    categorical = [name for name in features if name not in numeric]
    transforms = []
    if numeric:
        transforms.append(("numeric", SimpleImputer(strategy="median"), numeric))
    if categorical:
        transforms.append((
            "categorical",
            Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore")),
            ]),
            categorical,
        ))
    return Pipeline([
        ("preprocess", ColumnTransformer(transforms, remainder="drop")),
        ("model", RandomForestRegressor(
            n_estimators=500,
            min_samples_leaf=2,
            max_features=0.7,
            random_state=seed,
            n_jobs=-1,
        )),
    ])


def _metrics(observed: np.ndarray, predicted: np.ndarray) -> dict:
    absolute_error = np.abs(observed - predicted)
    spearman = pd.Series(observed).rank().corr(pd.Series(predicted).rank())
    mae = float(mean_absolute_error(observed, predicted))
    return {
        "mae_log10": mae,
        "mae_multiplicative_factor": float(np.power(10.0, mae)),
        "median_absolute_error_log10": float(np.median(absolute_error)),
        "rmse_log10": float(math.sqrt(mean_squared_error(observed, predicted))),
        "r2": float(r2_score(observed, predicted)),
        "spearman": None if pd.isna(spearman) else float(spearman),
        "within_2x_fraction": float(np.mean(absolute_error <= math.log10(2))),
        "within_3x_fraction": float(np.mean(absolute_error <= math.log10(3))),
        "within_10x_fraction": float(np.mean(absolute_error <= 1.0)),
    }


def closest_group_holdout(groups: np.ndarray, test_size: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Select whole groups whose combined rows are closest to the requested test share."""
    unique, counts = np.unique(groups, return_counts=True)
    if len(unique) < 2:
        raise ValueError("At least two independent groups are required.")
    target = len(groups) * test_size
    rng = np.random.RandomState(seed)
    order = rng.permutation(len(unique))
    unique = unique[order]
    counts = counts[order]

    best_indices = None
    best_score = None
    if len(unique) <= 20:
        candidates = (
            combo
            for size in range(1, len(unique))
            for combo in itertools.combinations(range(len(unique)), size)
        )
    else:
        candidates = (
            tuple(np.flatnonzero(rng.rand(len(unique)) < test_size)) for _ in range(5000)
        )
    for combo in candidates:
        if not combo or len(combo) == len(unique):
            continue
        rows = int(counts[list(combo)].sum())
        score = (abs(rows - target), len(combo))
        if best_score is None or score < best_score:
            best_indices, best_score = combo, score
    if best_indices is None:
        raise RuntimeError("Could not construct a non-empty grouped holdout.")
    test_groups = set(unique[list(best_indices)])
    test = np.flatnonzero(np.isin(groups, list(test_groups)))
    train = np.flatnonzero(~np.isin(groups, list(test_groups)))
    return train, test


def grouped_holdout(
    frame: pd.DataFrame,
    features: list[str],
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[dict, pd.DataFrame, pd.DataFrame, Pipeline]:
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")
    groups = frame["Paper_ID"].astype(str).to_numpy()
    if np.unique(groups).size < 2:
        raise ValueError("At least two independent Paper_ID groups are required.")

    X = frame[features]
    y = frame["_target_log10"].to_numpy(dtype=float)
    train, test = closest_group_holdout(groups, test_size, seed)

    model = make_model(frame.iloc[train], features, seed)
    model.fit(X.iloc[train], y[train])
    prediction = model.predict(X.iloc[test])

    dummy = DummyRegressor(strategy="median")
    dummy.fit(np.zeros((len(train), 1)), y[train])
    dummy_prediction = dummy.predict(np.zeros((len(test), 1)))

    train_papers = set(groups[train])
    test_papers = set(groups[test])
    if train_papers & test_papers:
        raise RuntimeError("Paper leakage detected in the train/test split.")

    metrics = {
        "model": _metrics(y[test], prediction),
        "median_baseline": _metrics(y[test], dummy_prediction),
        "n_rows_total": int(len(frame)),
        "n_rows_train": int(len(train)),
        "n_rows_test": int(len(test)),
        "n_papers_total": int(len(train_papers | test_papers)),
        "n_papers_train": int(len(train_papers)),
        "n_papers_test": int(len(test_papers)),
        "test_fraction_requested": float(test_size),
        "test_fraction_observed": float(len(test) / len(frame)),
        "split_strategy": "paper-grouped holdout optimized for requested row fraction",
        "feature_columns": features,
    }

    held_out = frame.iloc[test]
    predictions = pd.DataFrame({
        "Obs_ID": held_out["Obs_ID"].astype(str).to_numpy()
        if "Obs_ID" in held_out else held_out.index.astype(str),
        "Paper_ID": groups[test],
        "PFAS": held_out["PFAS"].astype(str).to_numpy() if "PFAS" in held_out else "",
        "Endpoint_Type": held_out["Endpoint_Type"].astype(str).to_numpy(),
        "observed_accumulation_factor": held_out["_target_native"].to_numpy(),
        "observed_log10_accumulation_factor": y[test],
        "predicted_log10_accumulation_factor": prediction,
        "predicted_accumulation_factor": np.power(10.0, prediction),
        "median_baseline_log10": dummy_prediction,
    })

    assignments = pd.DataFrame({
        "row_index": frame.index.astype(str),
        "Obs_ID": frame["Obs_ID"].astype(str).to_numpy()
        if "Obs_ID" in frame else frame.index.astype(str),
        "Paper_ID": groups,
        "split": np.where(np.isin(np.arange(len(frame)), test), "test", "train"),
    })
    final_model = clone(model).fit(X, y)
    return metrics, predictions, assignments, final_model


def leave_one_paper_out(
    frame: pd.DataFrame,
    features: list[str],
    seed: int = 42,
) -> tuple[dict, pd.DataFrame, pd.DataFrame, Pipeline]:
    """Evaluate every paper once as a completely unseen test set."""
    groups = frame["Paper_ID"].astype(str).to_numpy()
    papers = np.unique(groups)
    if len(papers) < 2:
        raise ValueError("At least two independent Paper_ID groups are required.")
    X = frame[features]
    y = frame["_target_log10"].to_numpy(dtype=float)
    prediction = np.full(len(frame), np.nan)
    dummy_prediction = np.full(len(frame), np.nan)
    per_paper = {}

    for fold, paper in enumerate(papers):
        test = np.flatnonzero(groups == paper)
        train = np.flatnonzero(groups != paper)
        model = make_model(frame.iloc[train], features, seed + fold)
        model.fit(X.iloc[train], y[train])
        prediction[test] = model.predict(X.iloc[test])
        dummy = DummyRegressor(strategy="median")
        dummy.fit(np.zeros((len(train), 1)), y[train])
        dummy_prediction[test] = dummy.predict(np.zeros((len(test), 1)))
        per_paper[paper] = {
            "n_test_rows": int(len(test)),
            "model": _metrics(y[test], prediction[test]),
            "median_baseline": _metrics(y[test], dummy_prediction[test]),
        }

    metrics = {
        "model": _metrics(y, prediction),
        "median_baseline": _metrics(y, dummy_prediction),
        "n_rows": int(len(frame)),
        "n_papers": int(len(papers)),
        "split_strategy": "leave-one-paper-out",
        "feature_columns": features,
        "per_paper": per_paper,
    }
    metrics["macro_paper_mae_log10"] = float(
        np.mean([result["model"]["mae_log10"] for result in per_paper.values()])
    )
    metrics["macro_paper_median_baseline_mae_log10"] = float(
        np.mean([result["median_baseline"]["mae_log10"] for result in per_paper.values()])
    )
    predictions = pd.DataFrame({
        "Obs_ID": frame["Obs_ID"].astype(str).to_numpy()
        if "Obs_ID" in frame else frame.index.astype(str),
        "Paper_ID": groups,
        "PFAS": frame["PFAS"].astype(str).to_numpy() if "PFAS" in frame else "",
        "Endpoint_Type": frame["Endpoint_Type"].astype(str).to_numpy(),
        "observed_accumulation_factor": frame["_target_native"].to_numpy(),
        "observed_log10_accumulation_factor": y,
        "predicted_log10_accumulation_factor": prediction,
        "predicted_accumulation_factor": np.power(10.0, prediction),
        "median_baseline_log10": dummy_prediction,
        "held_out_paper": groups,
    })
    assignments = predictions[["Obs_ID", "Paper_ID", "held_out_paper"]].copy()
    assignments["split"] = "test once; train in all other folds"
    final_model = make_model(frame, features, seed).fit(X, y)
    return metrics, predictions, assignments, final_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--sheet", default="Data")
    parser.add_argument("--target-column", default="Accumulation_Factor")
    parser.add_argument("--endpoint-column", default="Endpoint_Type")
    parser.add_argument("--allowed-endpoints", default=",".join(COMPATIBLE_ENDPOINTS))
    parser.add_argument("--feature-columns", help="Comma-separated explicit feature list")
    parser.add_argument("--output-dir", default="outputs/direct_baseline")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument(
        "--evaluation", choices=["grouped-holdout", "leave-one-paper-out"],
        default="grouped-holdout",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-samples", type=int, default=30)
    parser.add_argument("--audit-only", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    try:
        raw = load_table(args.input, args.sheet)
        allowed = tuple(
            value.strip().upper() for value in args.allowed_endpoints.split(",") if value.strip()
        )
        prepared, audit = prepare_rows(
            raw, args.target_column, args.endpoint_column, allowed
        )
        audit["minimum_rows_required"] = args.min_samples
        audit["ready"] = len(prepared) >= args.min_samples and audit["unique_papers"] >= 2
    except (OSError, ImportError, ValueError) as exc:
        audit = {"ready": False, "error": str(exc)}
        output.mkdir(parents=True, exist_ok=True)
        (output / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
        print(json.dumps(audit, indent=2))
        return 2

    (output / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))
    if args.audit_only:
        return 0
    if not audit["ready"]:
        print("Dataset is not ready for training; see audit.json.")
        return 2

    requested = (
        [value.strip() for value in args.feature_columns.split(",") if value.strip()]
        if args.feature_columns else None
    )
    features = choose_features(prepared, requested)
    if args.evaluation == "leave-one-paper-out":
        metrics, predictions, assignments, model = leave_one_paper_out(
            prepared, features, args.seed
        )
    else:
        metrics, predictions, assignments, model = grouped_holdout(
            prepared, features, args.test_size, args.seed
        )
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    predictions.to_csv(output / "test_predictions.csv", index=False)
    assignments.to_csv(output / "split_assignments.csv", index=False)
    joblib.dump(
        {"model": model, "features": features, "target": "log10_accumulation_factor"},
        output / "direct_accumulation_model.joblib",
    )
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

