"""Build the combined ITRC + Lechner + Hu + Wang modeling table."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

try:
    from scripts.prepare_itrc import normalize
except ModuleNotFoundError:  # Direct `python scripts/build_combined_dataset.py` execution.
    from prepare_itrc import normalize


WANG_SPECIES = {
    "Pa": "Phragmites australis",
    "Ao": "Alisma orientale",
    "Cp": "Cyperus papyrus",
    "Ci": "Canna indica",
    "Pc": "Pontederia cordata",
    "Ca": "Cyperus alternifolius",
    "Td": "Thalia dealbata",
    "Ad": "Arundo donax",
}

# Table S9 means. Units are x10^2 ng/g dry weight.
WANG_S9 = {
    "Pa": {"roots": (29.3, 337), "stems": (2.59, 3.31), "leaves": (1.23, 1.24)},
    "Ao": {"roots": (24.8, 129), "stems": (15.3, 8.37), "leaves": (11.3, 4.73)},
    "Cp": {"roots": (10.0, 87.4), "stems": (15.1, 21.4), "leaves": (9.08, 7.52)},
    "Ci": {"roots": (14.4, 89.3), "stems": (5.10, 8.86), "leaves": (1.14, 0.49)},
    "Pc": {"roots": (12.3, 74.8), "stems": (9.03, 8.79), "leaves": (4.16, 4.40)},
    "Ca": {"roots": (13.7, 53.3), "stems": (21.8, 20.6), "leaves": (2.12, 5.38)},
    "Td": {"roots": (11.9, 66.4), "stems": (1.53, 3.34), "leaves": (0.23, 1.63)},
    "Ad": {"roots": (6.53, 38.2), "stems": (2.64, 7.92), "leaves": (0.21, 0.98)},
}

WANG_WATER_UG_L = {"PFOA": 40.7, "PFOS": 32.9}


def wang_rows() -> pd.DataFrame:
    rows = []
    for code, tissues in WANG_S9.items():
        for organ, pair in tissues.items():
            for pfas, table_value in zip(("PFOA", "PFOS"), pair):
                concentration_ug_kg = table_value * 100.0
                factor = concentration_ug_kg / WANG_WATER_UG_L[pfas]
                rows.append({
                    "Obs_ID": f"W20-{code}-{organ}-{pfas}",
                    "Paper_ID": "W2020",
                    "PFAS": pfas,
                    "Endpoint_Type": "RCF" if organ == "roots" else "BCF",
                    "Reported_Term": "RCF" if organ == "roots" else "calculated tissue-water concentration factor",
                    "Source_Medium": "hydroponic solution",
                    "Plant_Species": WANG_SPECIES[code],
                    "Organ": organ,
                    "Accumulation_Factor": factor,
                    "Value_Type": "calculated_exact_from_reported_means",
                    "Numerator_Basis": "tissue dry weight concentration",
                    "Denominator_Basis": "measured mean hydroponic-water concentration",
                    "Target_Unit": "L/kg dw",
                    "Treatment": "30-day hydroponic PFOA+PFOS exposure",
                    "Exposure_Source": "1/2-strength Hoagland nutrient solution",
                    "Water_Conc": WANG_WATER_UG_L[pfas],
                    "Source_Row": "Wang 2020 SI Table S9; water means from study Methods",
                })
    return pd.DataFrame(rows)


def standardize_itrc(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["Reported_Term"] = frame["Endpoint_Type"]
    frame["Target_Unit"] = "source-specific concentration ratio"
    frame["Source_Row"] = "ITRC Table 5-2"
    frame["Treatment"] = ""
    frame["Exposure_Source"] = frame["Source_Medium"]
    # These workbook descriptors contain known errors; PubChem values replace them below.
    return frame.drop(columns=["Molecular_Weight", "C_Count"], errors="ignore")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--itrc", required=True, type=Path)
    parser.add_argument("--sheet-extract", required=True, type=Path)
    parser.add_argument("--descriptors", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    itrc = standardize_itrc(normalize(args.itrc))
    sheet = pd.read_csv(args.sheet_extract)
    wang = wang_rows()
    combined = pd.concat([itrc, sheet, wang], ignore_index=True, sort=False)

    descriptors = pd.read_csv(args.descriptors)
    descriptor_columns = [
        "PFAS", "CID", "ConnectivitySMILES", "MolecularFormula", "MolecularWeight",
        "XLogP", "TPSA", "HBondDonorCount", "HBondAcceptorCount", "RotatableBondCount",
        "HeavyAtomCount", "Charge", "Total_Carbon_Count", "Fluorine_Count",
        "Descriptor_Source", "PubChem_URL",
    ]
    combined = combined.drop(columns=[c for c in descriptor_columns if c != "PFAS" and c in combined], errors="ignore")
    combined = combined.merge(descriptors[descriptor_columns], on="PFAS", how="left", validate="many_to_one")
    if combined["MolecularWeight"].isna().any():
        missing = sorted(combined.loc[combined["MolecularWeight"].isna(), "PFAS"].unique())
        raise ValueError(f"Missing PubChem descriptors for {missing}")
    if combined["Obs_ID"].duplicated().any():
        raise ValueError("Duplicate Obs_ID values in combined dataset")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(args.output, index=False)
    print(f"Wrote {len(combined)} rows from {combined['Paper_ID'].nunique()} papers")
    print(combined.groupby("Paper_ID").size().sort_values(ascending=False).to_string())
    print("\nEndpoints")
    print(combined["Endpoint_Type"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

