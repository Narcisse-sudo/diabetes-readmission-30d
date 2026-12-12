"""Passage du formulaire aux variables du modèle, prédiction et effet de chaque information."""

import warnings

import joblib
import numpy as np
import pandas as pd

from app.libelles import MEDICAMENTS
from app.schemas import SEJOUR_TYPE, Sejour
from readmission.preprocessing import (ADMISSION_SOURCE, ADMISSION_TYPE, CODES_INCONNUS, DISCHARGE, codes_fins,
                                       groupe_cim9, groupe_specialite, nouvelles_variables, regrouper)
from readmission.training import RESULTS_DIR

warnings.filterwarnings("ignore", message="Found unknown categories", category=UserWarning)

MODELE = joblib.load(RESULTS_DIR / "models" / "modele_final" / "modele_final_c10.joblib")

# Champs du formulaire regroupés pour expliquer la prédiction
GROUPES = {
    "Patient (âge, sexe, origine)": ["age", "sexe", "origine"],
    "Mode de sortie": ["sortie"],
    "Admission et spécialité": ["type_admission", "provenance", "specialite"],
    "Durée et soins du séjour": ["duree", "n_analyses", "n_actes", "n_medicaments"],
    "Diagnostic principal": ["diag_1"],
    "Autres diagnostics": ["diag_2", "diag_3", "n_diagnostics"],
    "Recours aux soins l'année précédente": ["n_consultations", "n_urgences", "n_hospitalisations"],
    "Séjours précédents du patient": ["n_sejours_avant", "n_rehosp30_avant", "sejour_prec_rehosp30"],
    "Examens et traitement du diabète": ["hba1c", "glycemie", "medicaments", "autre_medicament"],
    "Organisme payeur": ["payeur"],
}


def variables_du_modele(sejours: list[Sejour]) -> pd.DataFrame:
    """Construit les 47 variables du modèle, avec les mêmes règles que ``preprocess``.

    Parameters
    ----------
    sejours : list of Sejour
        Séjours saisis dans le formulaire.

    Returns
    -------
    pd.DataFrame
        Une ligne par séjour, dans l'ordre des colonnes du modèle.
    """
    meds = list(MEDICAMENTS)
    df = pd.DataFrame([{
        "race": s.origine,
        "gender": s.sexe,
        "age": int(s.age) + 5,
        "admission_type_id": s.type_admission,
        "discharge_disposition_id": s.sortie,
        "admission_source_id": s.provenance,
        "time_in_hospital": s.duree,
        "payer_code": s.payeur,
        "medical_specialty": s.specialite,
        "num_lab_procedures": s.n_analyses,
        "num_procedures": s.n_actes,
        "num_medications": s.n_medicaments,
        "number_outpatient": s.n_consultations,
        "number_emergency": s.n_urgences,
        "number_inpatient": s.n_hospitalisations,
        "diag_1": s.diag_1 or "Missing",
        "diag_2": s.diag_2 or "Missing",
        "diag_3": s.diag_3 or "Missing",
        "number_diagnoses": s.n_diagnostics,
        "max_glu_serum": s.glycemie,
        "A1Cresult": s.hba1c,
        **{m: s.medicaments.get(m, "No") for m in meds},
        "autre_med_rare": int(s.autre_medicament),
        "n_sejours_avant": s.n_sejours_avant,
        "n_rehosp30_avant": s.n_rehosp30_avant,
        "sejour_prec_rehosp30": int(s.sejour_prec_rehosp30) if s.n_sejours_avant else -1,
    } for s in sejours])

    # Codes d'origine et comptages, avant le regroupement des modalités
    df = pd.concat([df, codes_fins(df), nouvelles_variables(df, meds)], axis=1)

    # Dans la base, ces deux colonnes se déduisent des médicaments : le traitement est « modifié »
    # si une dose a changé ou si le patient prend au moins deux médicaments du diabète
    n_meds = df["n_meds_diabete"] + df["autre_med_rare"]
    df["diabetesMed"] = (n_meds > 0).map({True: "Yes", False: "No"})
    df["change"] = ((df["n_changements_dose"] > 0) | (n_meds >= 2)).map({True: "Ch", False: "No"})

    tables = {"admission_type_id": ADMISSION_TYPE, "discharge_disposition_id": DISCHARGE,
              "admission_source_id": ADMISSION_SOURCE}
    for col, table in tables.items():
        inconnus = [str(c) for c in CODES_INCONNUS[col]]
        df[col] = regrouper(df[col].replace(inconnus, "Missing"), table)
    for col in ["diag_1", "diag_2", "diag_3"]:
        df[col] = df[col].map(groupe_cim9)
    df["medical_specialty"] = df["medical_specialty"].map(groupe_specialite)

    return df[MODELE.feature_names_in_]


def evaluer(sejour: Sejour) -> dict:
    """Probabilité de réhospitalisation à 30 jours et odds ratio de chaque groupe d'informations.

    Parameters
    ----------
    sejour : Sejour
        Séjour saisi dans le formulaire.

    Returns
    -------
    dict
        ``probabilite`` du séjour, ``probabilite_type`` du séjour type et ``effets``,
        la liste des odds ratios, du plus éloigné de 1 au plus proche.

    Notes
    -----
    Le score de la logistique est le logarithme de la cote, p / (1 - p). C'est une somme, donc on
    obtient l'odds ratio d'un groupe en remplaçant ses champs par ceux du séjour type. La cote du
    séjour est exactement celle du séjour type multipliée par tous les odds ratios.
    """
    variantes = [sejour.model_copy(update={champ: getattr(SEJOUR_TYPE, champ) for champ in champs})
                 for champs in GROUPES.values()]
    X = variables_du_modele([sejour, SEJOUR_TYPE, *variantes])
    scores = MODELE.decision_function(X)
    probas = MODELE.predict_proba(X.head(2))[:, 1]

    ecarts = dict(zip(GROUPES, scores[0] - scores[2:]))
    noms = sorted(ecarts, key=lambda nom: abs(ecarts[nom]), reverse=True)
    return {
        "probabilite": float(probas[0]),
        "probabilite_type": float(probas[1]),
        "effets": [{"groupe": nom, "odds_ratio": float(np.exp(ecarts[nom]))} for nom in noms],
    }
