"""Nettoyage, regroupement des codes CIM-9, encodage des variables et définition de la cible (readmitted == "<30")."""

import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, OrdinalEncoder, FunctionTransformer
from sklearn.pipeline import Pipeline

# --------------------------------------------------------------------------
# Constantes 
# --------------------------------------------------------------------------

# Sorties par décès ou en soins palliatifs : réhospitalisation impossible ou hors sujet
CODES_EXCLUS = [11, 13, 14, 19, 20, 21]

# Médicaments utilisés dans moins de SEUIL_MEDS séjours 
SEUIL_MEDS = 100

COLS_CAT_NA = ["race", "payer_code", "medical_specialty", "diag_1", "diag_2", "diag_3"]

# Codes "inconnus" relevés dans IDS_mapping.csv
CODES_INCONNUS = {
    "admission_type_id": [5, 6, 8],
    "discharge_disposition_id": [18, 25, 26],
    "admission_source_id": [9, 15, 17, 20, 21],
}

ADMISSION_TYPE = {"1": "Emergency", "7": "Emergency", "2": "Urgent", "3": "Elective"}

DISCHARGE = {
    "1": "Home",
    "6": "Home_care", "8": "Home_care",
    "3": "Nursing", "4": "Nursing", "15": "Nursing", "24": "Nursing",
    "7": "Left_AMA",
    "2": "Transfer", "5": "Transfer", "9": "Transfer", "10": "Transfer", "22": "Transfer",
    "23": "Transfer", "27": "Transfer", "28": "Transfer", "29": "Transfer", "30": "Transfer",
}

ADMISSION_SOURCE = {
    "7": "Emergency_room",
    "1": "Referral", "2": "Referral", "3": "Referral",
    "4": "Transfer", "5": "Transfer", "6": "Transfer", "10": "Transfer",
    "18": "Transfer", "22": "Transfer", "25": "Transfer", "26": "Transfer",
}

SPECIALITES = ["InternalMedicine", "Cardiology", "Family/GeneralPractice", "Emergency/Trauma"]


# Comptages très asymétriques (beaucoup de 0, quelques valeurs extrêmes) : log1p avant standardisation
COLS_COMPTAGES = ["number_outpatient", "number_emergency", "number_inpatient"]

# Variables binaires 
BINAIRES = {
    "gender": ["Female", "Male"],
    "change": ["No", "Ch"],
    "diabetesMed": ["No", "Yes"],
}

# --------------------------------------------------------------------------
# Fonctions de regroupement
# --------------------------------------------------------------------------

def regrouper(serie: pd.Series, table: dict) -> pd.Series:
    """Applique la table ; garde "Missing" ; tout code absent de la table devient "Other"."""
    return serie.map(lambda c: "Missing" if c == "Missing" else table.get(c, "Other"))


def groupe_cim9(code: str) -> str:
    """Regroupe un code CIM-9 en grande famille de diagnostics ."""
    if code == "Missing":
        return "Missing"
    if code.startswith(("V", "E")):
        return "Other"
    if code.startswith("250"):
        return "Diabetes"
    x = float(code)
    if 390 <= x <= 459 or int(x) == 785:
        return "Circulatory"
    if 460 <= x <= 519 or int(x) == 786:
        return "Respiratory"
    if 520 <= x <= 579 or int(x) == 787:
        return "Digestive"
    if 800 <= x <= 999:
        return "Injury"
    if 710 <= x <= 739:
        return "Musculoskeletal"
    if 580 <= x <= 629 or int(x) == 788:
        return "Genitourinary"
    if 140 <= x <= 239:
        return "Neoplasms"
    return "Other"


def groupe_specialite(s: str) -> str:
    """Regroupement par sens médical"""
    if s == "Missing":
        return "Missing"
    if "Surg" in s:
        return "Surgery"
    if s in SPECIALITES:
        return s
    return "Other"


# --------------------------------------------------------------------------
# Pipeline de nettoyage
# --------------------------------------------------------------------------

def preprocess(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    
    df = raw.copy()

    # 1. Suppression des lignes
    df = df[~df["discharge_disposition_id"].isin(CODES_EXCLUS)]
    df = df[df["gender"] != "Unknown/Invalid"].reset_index(drop=True)

    # 2. Cible
    y = (df["readmitted"] == "<30").astype(int).rename("readmitted_30d")
    df = df.drop(columns="readmitted")

    # 3. Colonnes 
    groups = df["patient_nbr"]
    df = df.drop(columns=["encounter_id", "patient_nbr"])

    meds = df.loc[:, "metformin":"metformin-pioglitazone"].columns
    n_utilises = (df[meds] != "No").sum()
    meds_rares = n_utilises[n_utilises < SEUIL_MEDS].index.tolist()
    df["autre_med_rare"] = (df[meds_rares] != "No").any(axis=1).astype(int)
    df = df.drop(columns=meds_rares + ["weight"])

    # 4. Valeurs manquantes
    df[COLS_CAT_NA] = df[COLS_CAT_NA].fillna("Missing")
    for col, codes in CODES_INCONNUS.items():
        df[col] = df[col].astype(str)
        df.loc[df[col].isin([str(c) for c in codes]), col] = "Missing"

    # 5. Recodages
    df["age"] = df["age"].str[1:].str.split("-").str[0].astype(int) + 5
    df["admission_type_id"] = regrouper(df["admission_type_id"], ADMISSION_TYPE)
    df["discharge_disposition_id"] = regrouper(df["discharge_disposition_id"], DISCHARGE)
    df["admission_source_id"] = regrouper(df["admission_source_id"], ADMISSION_SOURCE)
    for col in ["diag_1", "diag_2", "diag_3"]:
        df[col] = df[col].map(groupe_cim9)
    df["medical_specialty"] = df["medical_specialty"].map(groupe_specialite)

    return df, y, groups


def transformation_comptages() -> Pipeline:
    """Transformation des comptages très asymétriques : log(1 + x), puis standardisation.

    Returns
    -------
    Pipeline
        Étapes ``log1p`` puis ``StandardScaler``.
    """
    return Pipeline([
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
    ])

def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Encodage des variables."""

    cols_num = X.select_dtypes("number").columns
    cols_autres_num = [c for c in cols_num if c not in COLS_COMPTAGES]
    cols_onehot = [c for c in X.columns if c not in cols_num and c not in BINAIRES]

    return ColumnTransformer([
        ("comptages", transformation_comptages(), COLS_COMPTAGES),
        ("num", StandardScaler(), cols_autres_num),
        ("bin", OrdinalEncoder(categories=list(BINAIRES.values())), list(BINAIRES)),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist",  min_frequency=50, drop="first", sparse_output = False), cols_onehot),
    ])

def colonnes_bayes_naif(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Sépare les colonnes en numériques (loi gaussienne) et catégorielles (loi catégorielle)."""
    
    cols_num = X.select_dtypes("number").columns.tolist()
    cols_num.remove("autre_med_rare")
    cols_cat = X.drop(columns=cols_num).columns.tolist()
    return cols_num, cols_cat


def build_preprocessor_nb(X: pd.DataFrame) -> ColumnTransformer:
    """Encodage des variables pour le Bayes naïf."""
   
    cols_num, cols_cat = colonnes_bayes_naif(X)
    cols_autres_num = [col for col in cols_num if col not in COLS_COMPTAGES]
    code_inconnu = X[cols_cat].nunique().max()

    encodeur = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=code_inconnu)
    return ColumnTransformer([
        ("comptages", transformation_comptages(), COLS_COMPTAGES),
        ("num", StandardScaler(), cols_autres_num),
        ("cat", encodeur, cols_cat),
    ])