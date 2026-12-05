"""Vérification des données avant toute modélisation : empreinte md5 et ordres de grandeur publiés."""

from readmission.data import MD5, md5, verify


MD5_DIABETIC_DATA = "502f0cc004e4cf71536ec2e61596e42f"
N_SEJOURS = 101_766
N_VARIABLES = 50
N_PATIENTS = 71_518
N_REHOSPITALISES_30J = 11_357


def test_empreinte_attendue_est_celle_de_la_fiche():
    assert MD5["diabetic_data.csv"] == MD5_DIABETIC_DATA


def test_verify_refuse_un_fichier_modifie(tmp_path):
    for nom in MD5:
        (tmp_path / nom).write_text("contenu modifié")
    assert not verify(tmp_path)


def test_verify_refuse_un_fichier_absent(tmp_path):
    assert not verify(tmp_path)


def test_md5_d_un_fichier_connu(tmp_path):
    fichier = tmp_path / "vide.txt"
    fichier.write_bytes(b"")
    assert md5(fichier) == "d41d8cd98f00b204e9800998ecf8427e"


def test_ordres_de_grandeur_publies(brut):
    assert brut.shape == (N_SEJOURS, N_VARIABLES)
    assert brut["patient_nbr"].nunique() == N_PATIENTS
    assert (brut["readmitted"] == "<30").sum() == N_REHOSPITALISES_30J


def test_none_reste_une_modalite(brut):
    for col in ["A1Cresult", "max_glu_serum"]:
        assert brut[col].isna().sum() == 0
        assert "None" in brut[col].unique()
