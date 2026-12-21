import numpy as np
import pandas as pd
import pytest

from pfas_bioaccumulation.baseline import (
    choose_features,
    closest_group_holdout,
    grouped_holdout,
    leave_one_paper_out,
    prepare_rows,
)


def synthetic_table():
    rng = np.random.RandomState(4)
    rows = []
    endpoints = ["BAF", "BCF", "RCF", "SCF", "FCF", "TF"]
    for paper in range(10):
        for index in range(12):
            carbon = [4, 6, 8, 10][index % 4]
            organ = "root" if index % 2 == 0 else "shoot"
            log_factor = 1.7 - 0.11 * carbon + (0.3 if organ == "root" else 0)
            log_factor += rng.normal(0, 0.04)
            rows.append({
                "Obs_ID": f"o{paper}-{index}",
                "Paper_ID": f"p{paper}",
                "PFAS": ["PFBA", "PFHxA", "PFOA", "PFDA"][index % 4],
                "PFAS_Class": "PFCA",
                "C_Count": carbon,
                "Endpoint_Type": endpoints[index % len(endpoints)],
                "Source_Medium": "soil",
                "Organ": organ,
                "Tissue_Conc": 10 ** (log_factor + 1),
                "Accumulation_Factor": 10 ** log_factor,
            })
    return pd.DataFrame(rows)


def test_prepare_keeps_compatible_endpoints_and_excludes_tf():
    frame = synthetic_table()
    prepared, audit = prepare_rows(frame)
    assert "TF" not in set(prepared["Endpoint_Type"])
    assert set(prepared["Endpoint_Type"]) == {"BAF", "BCF", "RCF", "SCF", "FCF"}
    assert audit["excluded_incompatible_endpoint"] == (frame["Endpoint_Type"] == "TF").sum()


def test_forbidden_target_or_concentration_features_are_rejected():
    prepared, _ = prepare_rows(synthetic_table())
    with pytest.raises(ValueError, match="cannot be predictors"):
        choose_features(prepared, ["PFAS", "Tissue_Conc"])


def test_80_20_grouped_holdout_has_no_paper_leakage():
    prepared, _ = prepare_rows(synthetic_table())
    features = choose_features(prepared)
    metrics, predictions, assignments, _ = grouped_holdout(
        prepared, features, test_size=0.2, seed=7
    )
    train_papers = set(assignments.loc[assignments["split"] == "train", "Paper_ID"])
    test_papers = set(assignments.loc[assignments["split"] == "test", "Paper_ID"])
    assert train_papers.isdisjoint(test_papers)
    assert metrics["n_papers_train"] == 8
    assert metrics["n_papers_test"] == 2
    assert len(predictions) == metrics["n_rows_test"]
    assert predictions["predicted_log10_accumulation_factor"].notna().all()


def test_grouped_split_optimizes_row_fraction_for_unequal_papers():
    groups = np.array(["large"] * 80 + ["medium"] * 20 + ["small"] * 5)
    train, test = closest_group_holdout(groups, 0.2, seed=42)
    assert len(test) == 20
    assert set(groups[train]).isdisjoint(set(groups[test]))


def test_leave_one_paper_out_predicts_every_row_once():
    prepared, _ = prepare_rows(synthetic_table())
    features = choose_features(prepared)
    metrics, predictions, assignments, _ = leave_one_paper_out(prepared, features, seed=7)
    assert len(predictions) == len(prepared)
    assert predictions["predicted_log10_accumulation_factor"].notna().all()
    assert metrics["n_papers"] == 10
    assert set(metrics["per_paper"]) == set(prepared["Paper_ID"])
    assert (assignments["Paper_ID"] == assignments["held_out_paper"]).all()
    assert 0 <= metrics["model"]["within_2x_fraction"] <= 1
    assert metrics["model"]["within_2x_fraction"] <= metrics["model"]["within_10x_fraction"]

