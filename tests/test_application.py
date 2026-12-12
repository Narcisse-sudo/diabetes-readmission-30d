"""Application : variables construites à partir du formulaire, contrôles et réponses de l'API."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.libelles import MEDICAMENTS, PAYEURS, PROVENANCES, SORTIES, SPECIALITES, TYPES_ADMISSION
from app.main import app
from app.prediction import MODELE, variables_du_modele
from app.schemas import SEJOUR_TYPE, Sejour

client = TestClient(app)


def saisie(**modifications):
    """Séjour type, avec quelques champs modifiés."""
    return SEJOUR_TYPE.model_dump() | modifications


def sejour_depuis_la_base(ligne, X_ligne):
    """Remplit le formulaire avec une ligne de la base. L'historique vient du pré-traitement."""
    return Sejour(
        age=ligne["age"][1:].split("-")[0],
        sexe=ligne["gender"],
        origine=ligne["race"],
        type_admission=str(ligne["admission_type_id"]),
        provenance=str(ligne["admission_source_id"]),
        sortie=str(ligne["discharge_disposition_id"]),
        specialite=ligne["medical_specialty"],
        payeur=ligne["payer_code"],
        duree=ligne["time_in_hospital"],
        n_analyses=ligne["num_lab_procedures"],
        n_actes=ligne["num_procedures"],
        n_medicaments=ligne["num_medications"],
        diag_1=ligne["diag_1"],
        diag_2=ligne["diag_2"],
        diag_3=ligne["diag_3"],
        n_diagnostics=ligne["number_diagnoses"],
        n_consultations=ligne["number_outpatient"],
        n_urgences=ligne["number_emergency"],
        n_hospitalisations=ligne["number_inpatient"],
        n_sejours_avant=X_ligne["n_sejours_avant"],
        n_rehosp30_avant=X_ligne["n_rehosp30_avant"],
        sejour_prec_rehosp30=X_ligne["sejour_prec_rehosp30"] == 1,
        hba1c=ligne["A1Cresult"],
        glycemie=ligne["max_glu_serum"],
        medicaments={m: ligne[m] for m in MEDICAMENTS},
        autre_medicament=False,
    )


def test_memes_variables_que_le_pretraitement(brut, pretraite):
    X, _, _ = pretraite
    brut = brut[~brut["discharge_disposition_id"].isin([11, 13, 14, 19, 20, 21])]
    brut = brut[brut["gender"] != "Unknown/Invalid"].reset_index(drop=True)
    brut = brut.fillna({"race": "Missing", "medical_specialty": "Missing", "payer_code": "Missing",
                        "diag_1": "", "diag_2": "", "diag_3": ""})
    proposes = (brut["discharge_disposition_id"].astype(str).isin(SORTIES)
                & brut["admission_source_id"].astype(str).isin(PROVENANCES)
                & brut["admission_type_id"].astype(str).isin(TYPES_ADMISSION)
                & brut["medical_specialty"].isin(SPECIALITES) & brut["payer_code"].isin(PAYEURS))
    # Le formulaire ne demande pas la dose des médicaments rares (0,2 % des séjours)
    proposes &= X["autre_med_rare"] == 0
    lignes = brut[proposes].sample(2000, random_state=0)

    sejours = [sejour_depuis_la_base(ligne, X.loc[i]) for i, ligne in lignes.iterrows()]
    obtenu = variables_du_modele(sejours)
    attendu = X.loc[lignes.index, MODELE.feature_names_in_].reset_index(drop=True)
    pd.testing.assert_frame_equal(obtenu, attendu, check_dtype=False)


def test_prediction_du_sejour_type():
    reponse = client.post("/api/prediction", json=saisie())
    assert reponse.status_code == 200
    resultat = reponse.json()
    assert 0 < resultat["probabilite"] < 1
    assert resultat["probabilite"] == resultat["probabilite_type"]
    assert all(e["odds_ratio"] == pytest.approx(1) for e in resultat["effets"])


def test_effets_tries_et_coherents():
    resultat = client.post("/api/prediction", json=saisie(n_hospitalisations=5, sortie="22")).json()
    effets = [abs(np.log(e["odds_ratio"])) for e in resultat["effets"]]
    assert effets == sorted(effets, reverse=True)
    assert {e["groupe"] for e in resultat["effets"][:2]} == {"Mode de sortie", "Recours aux soins l'année précédente"}


def test_le_produit_des_odds_ratios_redonne_la_cote():
    resultat = client.post("/api/prediction", json=saisie(
        age="60", sortie="22", diag_1="428", n_diagnostics=9, duree=8, n_hospitalisations=4, n_sejours_avant=4,
        n_rehosp30_avant=2, sejour_prec_rehosp30=True, hba1c=">8", medicaments={"insulin": "Up"})).json()
    cote = resultat["probabilite"] / (1 - resultat["probabilite"])
    cote_type = resultat["probabilite_type"] / (1 - resultat["probabilite_type"])
    assert cote == pytest.approx(cote_type * np.prod([e["odds_ratio"] for e in resultat["effets"]]))


@pytest.mark.parametrize("erreur", [
    {"duree": 0},
    {"sortie": "11"},
    {"diag_1": "grippe"},
    {"medicaments": {"aspirine": "Up"}},
    {"n_sejours_avant": 1, "n_rehosp30_avant": 2},
    {"n_sejours_avant": 1, "sejour_prec_rehosp30": True},
    {"champ_inconnu": 1},
])
def test_saisie_incorrecte_refusee(erreur):
    assert client.post("/api/prediction", json=saisie(**erreur)).status_code == 422


@pytest.mark.parametrize("champ", Sejour.model_fields)
def test_champ_oublie_refuse(champ):
    incomplet = saisie()
    del incomplet[champ]
    reponse = client.post("/api/prediction", json=incomplet)
    assert reponse.status_code == 422
    assert reponse.json()["detail"][0]["loc"] == ["body", champ]


def test_code_cim9_mis_au_format_de_la_base():
    assert Sejour(**saisie(diag_1="038")).diag_1 == "38"
    assert Sejour(**saisie(diag_1=" v57 ")).diag_1 == "V57"


@pytest.mark.parametrize("adresse", ["/", "/api/sante", "/api/options", "/api/resultats",
                                     "/static/style.css", "/static/app.js"])
def test_adresses_du_site(adresse):
    assert client.get(adresse).status_code == 200
