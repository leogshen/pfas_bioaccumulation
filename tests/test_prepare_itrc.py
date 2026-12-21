import math

from scripts.prepare_itrc import CARBON_COUNTS, choose_value, endpoint_for, pfas_class


def test_choose_value_prefers_reported_mean():
    assert choose_value(1, 9, 4) == (4.0, "reported_mean")


def test_choose_value_uses_single_entry():
    assert choose_value(None, 12.16, None) == (
        12.16, "reported_single_in_min_or_max_column"
    )


def test_choose_value_uses_geometric_midpoint_for_range():
    value, kind = choose_value(1, 9, None)
    assert math.isclose(value, 3.0)
    assert kind == "geometric_midpoint_of_range"


def test_endpoint_mapping_distinguishes_tissue_factors():
    assert endpoint_for("Blaine et al., 2014b", "Root") == "RCF"
    assert endpoint_for("Blaine et al., 2014b", "Shoot") == "SCF"
    assert endpoint_for("Blaine et al., 2014b", "Fruit") == "FCF"


def test_pfas_descriptors_are_decoded_from_acronyms():
    assert CARBON_COUNTS["PFOA"] == 8
    assert CARBON_COUNTS["PFTeDA"] == 14
    assert pfas_class("PFOA") == "PFCA"
    assert pfas_class("PFOS") == "PFSA"

