"""Cible, séjours retirés, historique du patient et codes d'origine."""

import pandas as pd

from readmission.preprocessing import CODES_EXCLUS, COLS_FINES, historique_patient


def sejours_gardes(brut):
    sortie_exclue = brut["discharge_disposition_id"].isin(CODES_EXCLUS)
    sexe_inconnu = brut["gender"] == "Unknown/Invalid"
    return brut[~sortie_exclue & ~sexe_inconnu]


def test_cible_vaut_1_seulement_pour_moins_de_30_jours(brut, pretraite):
    _, y, _ = pretraite
    attendu = (sejours_gardes(brut)["readmitted"] == "<30").astype(int)
    assert set(y.unique()) == {0, 1}
    assert (y.to_numpy() == attendu.to_numpy()).all()


def test_deces_et_soins_palliatifs_retires(brut, pretraite):
    X, _, _ = pretraite
    assert len(X) == len(sejours_gardes(brut))


def test_effectifs_apres_nettoyage(pretraite):
    X, y, groups = pretraite
    assert len(X) == 99_340
    assert groups.nunique() == 69_987


def test_identifiants_retires_des_variables(pretraite):
    X, _, _ = pretraite
    for col in ["encounter_id", "patient_nbr", "readmitted"]:
        assert col not in X.columns


def test_historique_compte_seulement_les_sejours_anterieurs():
    sejours = pd.DataFrame({"encounter_id": [30, 10, 20, 40, 50], "patient_nbr": [1, 1, 1, 2, 2]})
    y = pd.Series([0, 1, 0, 1, 0])
    historique = historique_patient(sejours, y)
    assert historique["n_sejours_avant"].tolist() == [2, 0, 1, 0, 1]
    assert historique["n_rehosp30_avant"].tolist() == [1, 0, 1, 0, 1]
    assert historique["sejour_prec_rehosp30"].tolist() == [0, -1, 1, -1, 1]


def test_historique_ne_depend_pas_des_sejours_futurs():
    sejours = pd.DataFrame({"encounter_id": [1, 2, 3], "patient_nbr": [7, 7, 7]})
    avant = historique_patient(sejours, pd.Series([1, 0, 0]))
    apres = historique_patient(sejours, pd.Series([1, 0, 1]))
    assert avant.equals(apres)


def test_codes_fins_sans_valeur_manquante(pretraite):
    X, _, _ = pretraite
    assert X[COLS_FINES].notna().all().all()
    assert (X["sortie_fine"].str.startswith("sortie_")).all()
