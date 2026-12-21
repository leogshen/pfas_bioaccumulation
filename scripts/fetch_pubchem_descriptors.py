"""Fetch a small, versioned PFAS descriptor table from PubChem PUG REST."""

from __future__ import annotations

import argparse
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd


PFAS_NAMES = {
    "PFBA": "perfluorobutanoic acid",
    "PFBS": "perfluorobutanesulfonic acid",
    "PFHxA": "perfluorohexanoic acid",
    "PFHxS": "perfluorohexanesulfonic acid",
    "PFHpA": "perfluoroheptanoic acid",
    "PFHpS": "perfluoroheptanesulfonic acid",
    "PFOA": "perfluorooctanoic acid",
    "PFOS": "perfluorooctanesulfonic acid",
    "PFNA": "perfluorononanoic acid",
    "PFDA": "perfluorodecanoic acid",
    "PFDS": "perfluorodecanesulfonic acid",
    "PFTrDA": "perfluorotridecanoic acid",
    "PFTeDA": "perfluorotetradecanoic acid",
    "6:2 FTSA": "6:2 fluorotelomer sulfonic acid",
}

PROPERTIES = [
    "ConnectivitySMILES", "MolecularFormula", "MolecularWeight", "XLogP", "TPSA",
    "HBondDonorCount", "HBondAcceptorCount", "RotatableBondCount", "HeavyAtomCount",
    "Charge",
]


def element_count(formula: str, element: str) -> int:
    import re

    match = re.search(fr"{element}(\d*)", formula)
    if not match:
        return 0
    return int(match.group(1) or 1)


def fetch(acronym: str, name: str) -> dict:
    encoded = urllib.parse.quote(name, safe="")
    props = ",".join(PROPERTIES)
    url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{encoded}/property/{props}/JSON"
    request = urllib.request.Request(url, headers={"User-Agent": "pfas-bioaccumulation/0.1"})
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.load(response)
    record = payload["PropertyTable"]["Properties"][0]
    formula = str(record.get("MolecularFormula", ""))
    record.update({
        "PFAS": acronym,
        "PubChem_Query_Name": name,
        "PubChem_URL": url,
        "Total_Carbon_Count": element_count(formula, "C"),
        "Fluorine_Count": element_count(formula, "F"),
        "Descriptor_Source": "PubChem PUG REST",
    })
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = []
    for acronym, name in PFAS_NAMES.items():
        rows.append(fetch(acronym, name))
        time.sleep(0.15)
    table = pd.DataFrame(rows).sort_values("PFAS")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(table[["PFAS", "CID", "MolecularFormula", "MolecularWeight", "XLogP", "TPSA"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

