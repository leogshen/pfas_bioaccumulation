"""Normalize ITRC Table 5-2 into one accumulation-factor row per table entry.

The source workbook mixes single values, ranges, and means. This script preserves the
original fields and records the rule used to select a modeling target:

* reported mean when present;
* the sole numeric Min/Max entry as a reported single value;
* identical Min and Max as a reported single value;
* geometric midpoint when only a non-degenerate range is available.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd


REFERENCE_IDS = {
    "Blaine et al., 2013": "Blaine2013",
    "Mudumbi et al., 2014": "Mudumbi2014",
    "Blaine et al., 2014a": "Blaine2014a",
    "Blaine et al., 2014b": "Blaine2014b",
    "Zhang et al., 2015": "Zhang2015",
    "Gobelius et al., 2017": "Gobelius2017",
}

CARBON_COUNTS = {
    "PFBA": 4, "PFBS": 4, "PFHxA": 6, "PFHxS": 6, "PFHpA": 7, "PFHpS": 7,
    "PFOA": 8, "PFOS": 8, "PFNA": 9, "PFDA": 10, "PFDS": 10,
    "PFTrDA": 13, "PFTeDA": 14, "6:2 FTSA": 8,
}


def pfas_class(acronym: str) -> str:
    if acronym.endswith("A"):
        return "PFCA"
    if acronym.endswith("S"):
        return "PFSA"
    if "FTSA" in acronym:
        return "FTSA"
    return "Other"


def endpoint_for(reference: str, material: str) -> str:
    material = material.strip().lower()
    if reference == "Blaine et al., 2013":
        return "BAF"
    if reference == "Mudumbi et al., 2014":
        return "BCF"
    if reference == "Blaine et al., 2014a":
        return "FCF" if material == "fruit" else "BAF"
    if reference == "Blaine et al., 2014b":
        return {"root": "RCF", "roots": "RCF", "shoot": "SCF", "fruit": "FCF"}.get(
            material, "BAF"
        )
    if reference in {"Zhang et al., 2015", "Gobelius et al., 2017"}:
        return "BCF"
    raise ValueError(f"No endpoint mapping for reference {reference!r}")


def medium_for(reference: str, species: str) -> str:
    species_lower = species.lower()
    if "groundwater" in species_lower:
        return "groundwater"
    if "soil" in species_lower:
        return "soil"
    if reference == "Mudumbi et al., 2014":
        return "sediment"
    if reference == "Blaine et al., 2014a":
        return "estimated soil from irrigation water"
    if reference in {"Blaine et al., 2013", "Blaine et al., 2014b"}:
        return "soil"
    return "unspecified environmental medium"


def choose_value(minimum, maximum, mean):
    values = [pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
              for value in (minimum, maximum, mean)]
    minimum, maximum, mean = values
    if pd.notna(mean) and mean > 0:
        return float(mean), "reported_mean"
    present = [float(value) for value in (minimum, maximum) if pd.notna(value) and value > 0]
    if len(present) == 1:
        return present[0], "reported_single_in_min_or_max_column"
    if len(present) == 2 and math.isclose(present[0], present[1]):
        return present[0], "reported_single_min_equals_max"
    if len(present) == 2:
        return float(math.sqrt(present[0] * present[1])), "geometric_midpoint_of_range"
    return np.nan, "missing"


def normalize(source: Path) -> pd.DataFrame:
    raw = pd.read_excel(source, sheet_name="BCF, BAF, BMF", header=None)
    data = raw.iloc[6:, :12].copy()
    data.columns = [
        "PFAS_Name", "PFAS", "Molecular_Weight", "Molecular_Formula", "CAS",
        "Reported_Min", "Reported_Max", "Reported_Mean", "Plant_Species",
        "Organ", "Reference", "Source_Note",
    ]
    for column in ["PFAS_Name", "PFAS", "Molecular_Weight", "Molecular_Formula", "CAS"]:
        data[column] = data[column].ffill()

    data["Reference"] = data["Reference"].astype("string").str.strip()
    data = data.loc[data["Reference"].isin(REFERENCE_IDS)].copy()
    selected = data.apply(
        lambda row: choose_value(row["Reported_Min"], row["Reported_Max"], row["Reported_Mean"]),
        axis=1,
        result_type="expand",
    )
    data["Accumulation_Factor"] = selected[0]
    data["Value_Type"] = selected[1]
    data = data.loc[data["Accumulation_Factor"].notna()].copy()

    data["Paper_ID"] = data["Reference"].map(REFERENCE_IDS)
    data["Endpoint_Type"] = data.apply(
        lambda row: endpoint_for(str(row["Reference"]), str(row["Organ"])), axis=1
    )
    data["Source_Medium"] = data.apply(
        lambda row: medium_for(str(row["Reference"]), str(row["Plant_Species"])), axis=1
    )
    data["Numerator_Basis"] = "plant tissue concentration; source-specific dry/wet basis"
    data["Denominator_Basis"] = data["Source_Medium"] + " concentration; source-specific basis"
    data["Obs_ID"] = [f"ITRC-{index + 1:04d}" for index in range(len(data))]
    data["Source_Dataset"] = "ITRC Table 5-2 Plants BCF-BAF, April 2020"
    data["C_Count"] = data["PFAS"].map(CARBON_COUNTS)
    data["PFAS_Class"] = data["PFAS"].astype(str).map(pfas_class)
    return data.reset_index(drop=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    normalized = normalize(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    normalized.to_csv(args.output, index=False)
    print(f"Wrote {len(normalized)} rows from {normalized['Paper_ID'].nunique()} papers")
    print(normalized["Endpoint_Type"].value_counts().to_string())
    print(normalized["Value_Type"].value_counts().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

