"""Définition exacte de la cible et séjours retirés par le pré-traitement."""

from readmission.preprocessing import CODES_EXCLUS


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
