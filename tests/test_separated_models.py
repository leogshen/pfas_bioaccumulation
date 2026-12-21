import pandas as pd

from scripts.compare_separated_models import define_partitions, tissue_group


def test_tissue_group_normalization():
    assert tissue_group("Leaves/Tree Tissue") == "leaf"
    assert tissue_group("Needles") == "leaf"
    assert tissue_group("Root") == "root"
    assert tissue_group("Shoot") == "shoot"
    assert tissue_group("leaves stalks and roots") == "mixed"


def test_lechner_wet_dry_rows_are_excluded_from_soil_model():
    frame = pd.DataFrame({
        "Source_Medium": ["soil", "soil", "hydroponic solution"],
        "Numerator_Basis": ["plant wet substance", "plant tissue dry weight", "tissue dry weight concentration"],
        "Organ": ["foliage", "Leaves", "roots"],
        "Paper_ID": ["L2011", "A", "W2020"],
    })
    partitions = define_partitions(frame)
    assert "L2011" not in set(partitions["soil_all_tissues"]["frame"]["Paper_ID"])
    assert set(partitions["water_all_tissues"]["frame"]["Paper_ID"]) == {"W2020"}

