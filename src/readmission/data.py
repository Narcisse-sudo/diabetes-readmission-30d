"""Téléchargement, vérification et chargement du jeu UCI Diabetes 130-US."""

from pathlib import Path
import hashlib
import io
import zipfile
import requests
import pandas as pd


# Source : UCI Machine Learning Repository, id 296, licence CC BY 4.0.
# Strack et al. (2014), BioMed Research International, doi:10.1155/2014/781670
URL = (
    "https://archive.ics.uci.edu/static/public/296/"
    "diabetes+130-us+hospitals+for+years+1999-2008.zip"
)

# Empreinte md5 attendue de chaque fichier
MD5 = {
    "diabetic_data.csv": "502f0cc004e4cf71536ec2e61596e42f",
    "IDS_mapping.csv": "e17b3b3ffa348d0a47a9bb3c92b218b3",
}

# Dossier des données brutes
RAW_DIR = Path(__file__).parent.parent.parent / "data" / "raw"


# --------------------------------------------------------------------------
# Fonctions
# --------------------------------------------------------------------------

def md5(path: Path) -> str:
    """Calcule l'empreinte md5 d'un fichier.

    Parameters
    ----------
    path : Path
        Chemin du fichier.

    Returns
    -------
    str
        Empreinte md5 en hexadécimal.
    """

    h = hashlib.md5()
    with open(path, "rb") as f:
        for bloc in iter(lambda: f.read(1 << 20), b""): # On lit par blocs de 1 Mo
            h.update(bloc)
    return h.hexdigest()

def verify(raw_dir: Path = RAW_DIR) -> bool:
    """Vérifie la présence et l'empreinte md5 des fichiers attendus.

    Parameters
    ----------
    raw_dir : Path, default=RAW_DIR
        Dossier des données brutes.

    Returns
    -------
    bool
        True si chaque fichier existe et a l'empreinte attendue.
    """
    return all(
        (raw_dir / nom).exists() and md5(raw_dir / nom) == attendu for nom, attendu in MD5.items()
    )

def download(raw_dir: Path=RAW_DIR, force : bool = False) -> Path:
    """Télécharge l'archive UCI et extrait les fichiers CSV.

    Le téléchargement est ignoré si les fichiers sont déjà présents et vérifiés.

    Parameters
    ----------
    raw_dir : Path, default=RAW_DIR
        Dossier de destination.
    force : bool, default=False
        Retélécharge même si les fichiers sont présents.

    Returns
    -------
    Path
        Chemin de diabetic_data.csv.

    Raises
    ------
    ValueError
        Si l'empreinte md5 d'un fichier extrait est incorrecte.
    """

    raw_dir.mkdir(parents=True, exist_ok=True)
    if not force and verify(raw_dir):
        print(f"Données déjà présentes et vérifiées dans {raw_dir}.")
        return raw_dir / "diabetic_data.csv"

    print(f"Téléchargement de {URL}...")
    r  = requests.get(URL, timeout=120)
    r.raise_for_status() # Lève une exception si le téléchargement a échoué

    with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
        for nom in MD5.keys():
            (raw_dir / nom).write_bytes(zf.read(nom))

    for nom, attendu in MD5.items():
        obtenu = md5(raw_dir / nom)
        if obtenu != attendu:
            raise ValueError(f"Empreinte md5 incorrecte pour {nom}: attendu {attendu}, obtenu {obtenu}")
        print(f"{nom} : md5 OK ({obtenu})")  
    return raw_dir / "diabetic_data.csv"       

def load(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Charge diabetic_data.csv.

    Parameters
    ----------
    raw_dir : Path, default=RAW_DIR
        Dossier des données brutes.

    Returns
    -------
    pd.DataFrame
        101 766 séjours et 50 variables.

    Notes
    -----
    Les valeurs manquantes sont codées "?". L'option keep_default_na=False empêche pandas
    de lire la modalité "None" comme une valeur manquante. Dans A1Cresult et max_glu_serum,
    "None" signifie que le test n'a pas été réalisé.
    """
    return pd.read_csv(
        raw_dir / "diabetic_data.csv",
        na_values="?",
        keep_default_na=False,
        low_memory=False,
    )