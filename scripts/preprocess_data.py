"""Pré-traitement des données brutes.

Usage
-----
    uv run python scripts/preprocess_data.py

Entrée : data/raw/diabetic_data.csv (téléchargé si absent).
Sortie : data/processed/diabetic_clean.csv.
"""

import pandas as pd

from readmission.data import RAW_DIR, download, load
from readmission.preprocessing import preprocess

PROCESSED_DIR = RAW_DIR.parent / "processed"

if __name__ == "__main__":
    download()                         
    X, y, groups = preprocess(load())

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    chemin = PROCESSED_DIR / "diabetic_clean.csv"
    pd.concat([X, groups, y], axis=1).to_csv(chemin, index=False)

    print(f"{X.shape[0]} séjours x {X.shape[1]} variables, {groups.nunique()} patients")
    print(f"Part de réhospitalisations < 30 j : {y.mean():.4f}")
    print(f"Enregistré : {chemin}")
