"""Télécharge le jeu UCI dans data/raw et vérifie son empreinte md5.

Exemple : python scripts/download_data.py
          python scripts/download_data.py --force   # retélécharge même si présent
"""

import argparse
from readmission.data import download, load

if __name__ == "__main__":  
    parser = argparse.ArgumentParser(description="Télécharge le jeu UCI Diabetes 130-US.")
    parser.add_argument(
        "--force",
        action="store_true",  
        help="retélécharger même si les fichiers sont déjà présents",
    )
    args = parser.parse_args()

    download(force=args.force)
    df = load()

    # Contrôle 
    print(f"{df.shape[0]} séjours x {df.shape[1]} variables, "
          f"{df['patient_nbr'].nunique()} patients")
    print(df["readmitted"].value_counts().to_string())
