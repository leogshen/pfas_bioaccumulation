from scripts.build_combined_dataset import WANG_S9, wang_rows


def test_wang_expands_to_48_tissue_factors():
    rows = wang_rows()
    assert len(rows) == 48
    assert rows["Obs_ID"].nunique() == 48


def test_wang_pfoa_root_factor_reproduces_reported_rcf():
    rows = wang_rows().set_index("Obs_ID")
    assert abs(rows.loc["W20-Pa-roots-PFOA", "Accumulation_Factor"] - 72.0) < 0.1


def test_wang_source_matrix_is_complete():
    assert len(WANG_S9) == 8
    assert all(set(tissues) == {"roots", "stems", "leaves"} for tissues in WANG_S9.values())

