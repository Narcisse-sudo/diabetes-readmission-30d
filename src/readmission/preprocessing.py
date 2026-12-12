"""Nettoyage des données, regroupement des modalités et encodage des variables."""

import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (OneHotEncoder, StandardScaler, OrdinalEncoder, FunctionTransformer,
                                   TargetEncoder)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from readmission.split import SEED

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

# Codes d'origine, avant regroupement : trop de modalités pour un one-hot, encodés par la moyenne de la cible
COLS_FINES = ["diag_1_fin", "diag_2_fin", "diag_3_fin", "specialite_fine", "sortie_fine", "source_fine"]

# --------------------------------------------------------------------------
# Fonctions de regroupement
# --------------------------------------------------------------------------

def regrouper(serie: pd.Series, table: dict) -> pd.Series:
    """Regroupe les codes d'une variable selon une table de correspondance.

    Parameters
    ----------
    serie : pd.Series
        Codes à regrouper.
    table : dict
        Correspondance entre code et groupe.

    Returns
    -------
    pd.Series
        Groupes. "Missing" est conservé et un code absent de la table devient "Other".
    """
    return serie.map(lambda c: "Missing" if c == "Missing" else table.get(c, "Other"))


def groupe_cim9(code: str) -> str:
    """Regroupe un code CIM-9 en grande famille de diagnostics.

    Parameters
    ----------
    code : str
        Code CIM-9, ou "Missing".

    Returns
    -------
    str
        Famille de diagnostics (Circulatory, Respiratory, Diabetes, etc.).
    """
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
    """Regroupe une spécialité médicale.

    Parameters
    ----------
    s : str
        Spécialité du médecin admettant.

    Returns
    -------
    str
        La spécialité si elle est fréquente, "Surgery" pour les chirurgies, "Other" sinon.
    """
    if s == "Missing":
        return "Missing"
    if "Surg" in s:
        return "Surgery"
    if s in SPECIALITES:
        return s
    return "Other"


# --------------------------------------------------------------------------
# Variables construites
# --------------------------------------------------------------------------

def historique_patient(df: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Historique du patient dans la base, construit avec ses seuls séjours antérieurs.

    Parameters
    ----------
    df : pd.DataFrame
        Séjours, avec encounter_id et patient_nbr.
    y : pd.Series
        Cible de chaque séjour, alignée sur ``df``.

    Returns
    -------
    pd.DataFrame
        n_sejours_avant (nombre de séjours antérieurs), n_rehosp30_avant (nombre de séjours
        antérieurs suivis d'une réhospitalisation à moins de 30 jours) et sejour_prec_rehosp30
        (cible du séjour précédent, -1 s'il n'y en a pas). Même index que ``df``.

    Notes
    -----
    L'ordre des séjours d'un patient est celui des encounter_id. La base ne donne pas de date,
    on suppose donc que les numéros de séjour croissent avec le temps.
    """
    ordre = df[["encounter_id", "patient_nbr"]].assign(cible=y).sort_values("encounter_id")
    par_patient = ordre.groupby("patient_nbr")
    precedent = par_patient["cible"].shift(1)
    historique = pd.DataFrame({
        "n_sejours_avant": par_patient.cumcount(),
        "n_rehosp30_avant": precedent.fillna(0).groupby(ordre["patient_nbr"]).cumsum().astype(int),
        "sejour_prec_rehosp30": precedent.fillna(-1).astype(int),
    })
    return historique.sort_index()


def codes_fins(df: pd.DataFrame) -> pd.DataFrame:
    """Codes d'origine des diagnostics, de la spécialité et des modes d'admission et de sortie.

    Parameters
    ----------
    df : pd.DataFrame
        Séjours bruts, avant regroupement des modalités.

    Returns
    -------
    pd.DataFrame
        Colonnes ``COLS_FINES``. Les diagnostics sont gardés à 3 caractères (250.13 devient 250).
    """
    fins = pd.DataFrame(index=df.index)
    for col in ["diag_1", "diag_2", "diag_3"]:
        fins[col + "_fin"] = df[col].fillna("Missing").astype(str).str.split(".").str[0]
    fins["specialite_fine"] = df["medical_specialty"].fillna("Missing")
    fins["sortie_fine"] = "sortie_" + df["discharge_disposition_id"].astype(str)
    fins["source_fine"] = "source_" + df["admission_source_id"].astype(str)
    return fins


def nouvelles_variables(df: pd.DataFrame, meds: list[str]) -> pd.DataFrame:
    """Variables construites à partir des colonnes existantes.

    Parameters
    ----------
    df : pd.DataFrame
        Séjours.
    meds : list of str
        Colonnes des médicaments du diabète.

    Returns
    -------
    pd.DataFrame
        visites_annee (consultations, urgences et hospitalisations de l'année précédente),
        n_meds_diabete (médicaments pris) et n_changements_dose (doses augmentées ou diminuées).
    """
    return pd.DataFrame({
        "visites_annee": df["number_outpatient"] + df["number_emergency"] + df["number_inpatient"],
        "n_meds_diabete": (df[meds] != "No").sum(axis=1),
        "n_changements_dose": df[meds].isin(["Up", "Down"]).sum(axis=1),
    })


# --------------------------------------------------------------------------
# Pipeline de nettoyage
# --------------------------------------------------------------------------

def preprocess(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Nettoie les données brutes et définit la cible.

    Parameters
    ----------
    raw : pd.DataFrame
        Données renvoyées par ``load``.

    Returns
    -------
    X : pd.DataFrame
        Variables explicatives nettoyées.
    y : pd.Series
        Cible readmitted_30d, égale à 1 si le patient est réhospitalisé à moins de 30 jours.
    groups : pd.Series
        Identifiant du patient de chaque séjour.

    Notes
    -----
    Les séjours terminés par un décès ou une sortie en soins palliatifs sont retirés.
    Les médicaments rares sont regroupés dans la variable autre_med_rare.
    Sont ajoutés l'historique du patient (``historique_patient``), les codes d'origine
    (``codes_fins``) et trois variables construites (``nouvelles_variables``).
    """

    df = raw.copy()

    #  Suppression des lignes
    df = df[~df["discharge_disposition_id"].isin(CODES_EXCLUS)]
    df = df[df["gender"] != "Unknown/Invalid"].reset_index(drop=True)

    #  Cible
    y = (df["readmitted"] == "<30").astype(int).rename("readmitted_30d")
    df = df.drop(columns="readmitted")

    #  Historique du patient et codes d'origine, avant de retirer les identifiants
    historique = historique_patient(df, y)
    fins = codes_fins(df)

    #  Colonnes
    groups = df["patient_nbr"]
    df = df.drop(columns=["encounter_id", "patient_nbr"])

    meds = df.loc[:, "metformin":"metformin-pioglitazone"].columns
    n_utilises = (df[meds] != "No").sum()
    meds_rares = n_utilises[n_utilises < SEUIL_MEDS].index.tolist()
    df["autre_med_rare"] = (df[meds_rares] != "No").any(axis=1).astype(int)
    df = df.drop(columns=meds_rares + ["weight"])
    meds_gardes = [m for m in meds if m not in meds_rares]

    #  Valeurs manquantes
    df[COLS_CAT_NA] = df[COLS_CAT_NA].fillna("Missing")
    for col, codes in CODES_INCONNUS.items():
        df[col] = df[col].astype(str)
        df.loc[df[col].isin([str(c) for c in codes]), col] = "Missing"

    # Recodages
    df["age"] = df["age"].str[1:].str.split("-").str[0].astype(int) + 5
    df["admission_type_id"] = regrouper(df["admission_type_id"], ADMISSION_TYPE)
    df["discharge_disposition_id"] = regrouper(df["discharge_disposition_id"], DISCHARGE)
    df["admission_source_id"] = regrouper(df["admission_source_id"], ADMISSION_SOURCE)
    for col in ["diag_1", "diag_2", "diag_3"]:
        df[col] = df[col].map(groupe_cim9)
    df["medical_specialty"] = df["medical_specialty"].map(groupe_specialite)

    # Variables construites
    df = pd.concat([df, nouvelles_variables(df, meds_gardes), historique, fins], axis=1)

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


def encodeur_cible() -> TargetEncoder:
    """Encodage par la moyenne de la cible, avec un découpage interne fixé.

    Returns
    -------
    TargetEncoder
        Validation croisée interne à 5 plis stratifiés, mélangés avec la graine ``SEED``.
    """
    return TargetEncoder(cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED))


def encodage_codes_fins() -> Pipeline:
    """Encodage des codes d'origine par la moyenne de la cible, puis standardisation.

    Returns
    -------
    Pipeline
        Étapes ``TargetEncoder`` puis ``StandardScaler``.

    Notes
    -----
    Pendant l'apprentissage, ``TargetEncoder`` calcule la moyenne de chaque modalité par une
    validation croisée interne : un séjour n'est jamais codé avec sa propre cible.
    """
    return Pipeline([
        ("cible", encodeur_cible()),
        ("scale", StandardScaler()),
    ])

def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Encodage des variables pour la logistique, la LDA, les k-PPV et la forêt.

    Parameters
    ----------
    X : pd.DataFrame
        Données après ``preprocess``.

    Returns
    -------
    ColumnTransformer
        Comptages en log(1 + x) puis standardisés, autres numériques standardisées,
        binaires codées 0/1, codes d'origine encodés par la moyenne de la cible
        et autres catégorielles en one-hot.
    """

    cols_num = X.select_dtypes("number").columns
    cols_autres_num = [c for c in cols_num if c not in COLS_COMPTAGES]
    cols_fines = [c for c in COLS_FINES if c in X.columns]
    cols_onehot = [c for c in X.columns if c not in cols_num and c not in BINAIRES and c not in cols_fines]

    return ColumnTransformer([
        ("comptages", transformation_comptages(), COLS_COMPTAGES),
        ("num", StandardScaler(), cols_autres_num),
        ("bin", OrdinalEncoder(categories=list(BINAIRES.values())), list(BINAIRES)),
        ("fins", encodage_codes_fins(), cols_fines),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist",  min_frequency=50, drop="first", sparse_output = False), cols_onehot),
    ])

def colonnes_bayes_naif(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Sépare les colonnes pour le Bayes naïf.

    Parameters
    ----------
    X : pd.DataFrame
        Données après ``preprocess``.

    Returns
    -------
    cols_num : list of str
        Colonnes numériques, modélisées par une loi gaussienne. Les codes d'origine,
        encodés par la moyenne de la cible, sont placés à la fin.
    cols_cat : list of str
        Autres colonnes, modélisées par une loi catégorielle (autre_med_rare comprise).
    """
    
    cols_fines = [c for c in COLS_FINES if c in X.columns]
    cols_num = X.select_dtypes("number").columns.tolist()
    cols_num.remove("autre_med_rare")
    cols_cat = X.drop(columns=cols_num + cols_fines).columns.tolist()
    cols_num = cols_num + cols_fines
    return cols_num, cols_cat


def build_preprocessor_nb(X: pd.DataFrame) -> ColumnTransformer:
    """Encodage des variables pour le Bayes naïf.

    Parameters
    ----------
    X : pd.DataFrame
        Données après ``preprocess``.

    Returns
    -------
    ColumnTransformer
        Colonnes numériques transformées en premier (codes d'origine encodés par la moyenne
        de la cible), puis catégorielles codées par des entiers. Une modalité inconnue reçoit
        un code réservé.
    """
   
    cols_num, cols_cat = colonnes_bayes_naif(X)
    cols_fines = [col for col in cols_num if col in COLS_FINES]
    cols_autres_num = [col for col in cols_num if col not in COLS_COMPTAGES and col not in cols_fines]
    code_inconnu = X[cols_cat].nunique().max()

    encodeur = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=code_inconnu)
    return ColumnTransformer([
        ("comptages", transformation_comptages(), COLS_COMPTAGES),
        ("num", StandardScaler(), cols_autres_num),
        ("fins", encodage_codes_fins(), cols_fines),
        ("cat", encodeur, cols_cat),
    ])