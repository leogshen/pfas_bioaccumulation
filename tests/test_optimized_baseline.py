import pandas as pd

from scripts.optimize_soil_baseline import candidate_grid, features_for


def test_candidate_grid_has_linear_and_tree_families():
    models = {candidate.model for candidate in candidate_grid()}
    assert {"ridge", "elastic_net", "random_forest", "extra_trees", "hist_gradient_boosting"} <= models


def test_descriptor_track_does_not_use_pfas_identity():
    frame = pd.DataFrame({
        "PFAS": ["PFOA"],
        "PFAS_Class": ["PFCA"],
        "MolecularWeight": [414.07],
        "Tissue_Group": ["leaf"],
    })
    assert "PFAS" not in features_for(frame, "descriptors_context")
    assert "PFAS" in features_for(frame, "identity_context")
