"""Évaluation sur le jeu de test du modèle retenu, la régression logistique.

Le gradient boosting est évalué à côté, comme point de comparaison.

Usage
-----
    uv run python scripts/evaluate.py

Entrées : data/processed/diabetic_clean.csv et les deux modèles de results/models/.
Sorties : test_risque_selon_c.csv, test_intervalles_confiance.csv,
test_contre_validation_croisee.csv, test_alertes.csv et test_courbe_couts.csv, dans results/tables/.
"""

import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, confusion_matrix, roc_auc_score

from readmission.evaluation import RAPPORTS_COUT, cout_moyen, risque, seuil_bayes
from readmission.split import split_train_test
from readmission.training import PROCESSED, RESULTS_DIR

warnings.filterwarnings("ignore", message="Found unknown categories", category=UserWarning)

TABLES = RESULTS_DIR / "tables"
# Dossier de chaque modèle : le modèle final (une logistique), puis le point de comparaison
MODELES = {"logistique": "modele_final", "gradient_boosting": "gradient_boosting"}
C = 10
N_TIRAGES = 1000


def donnees_test():
    """Relit les données pré-traitées et renvoie la partie test.

    Returns
    -------
    X_test : pandas.DataFrame
        Variables des séjours de test.
    y_test : pandas.Series
        1 si le patient est réhospitalisé à moins de 30 jours, 0 sinon.
    groups_test : pandas.Series
        Identifiant du patient de chaque séjour.
    """
    df = pd.read_csv(PROCESSED, keep_default_na=False)
    y = df["readmitted_30d"]
    groups = df["patient_nbr"]
    X = df.drop(columns=["readmitted_30d", "patient_nbr"])
    _, X_test, _, y_test, _, groups_test = split_train_test(X, y, groups)
    return X_test, y_test, groups_test


def cout_par_sejour(y, alerte, c):
    """Coût de chaque séjour : c pour un réhospitalisé raté, 1 pour une fausse alerte.

    Parameters
    ----------
    y : numpy.ndarray
        Réalité (0 ou 1).
    alerte : numpy.ndarray
        Décision (0 ou 1).
    c : float
        Coût d'un faux négatif.

    Returns
    -------
    numpy.ndarray
        Coût de chaque séjour.
    """
    rate = (y == 1) & (alerte == 0)
    fausse_alerte = (y == 0) & (alerte == 1)
    return np.where(rate, c, 0) + np.where(fausse_alerte, 1, 0)


def risque_selon_c(y_test, probas, regle_test, couts=RAPPORTS_COUT):
    """Risque des deux modèles et des trois règles simples pour chaque valeur de c.

    Parameters
    ----------
    y_test : pandas.Series
        Réalité (0 ou 1).
    probas : dict
        Probabilités de chaque modèle.
    regle_test : pandas.Series
        Décision de la règle métier.
    couts : list of int, default=RAPPORTS_COUT
        Valeurs de c.

    Returns
    -------
    pandas.DataFrame
        Une ligne par valeur de c.
    """
    n = len(y_test)
    return pd.DataFrame({
        "c": couts,
        "seuil": [seuil_bayes(c) for c in couts],
        "jamais_alerter": [cout_moyen(y_test, np.zeros(n), c) for c in couts],
        "toujours_alerter": [cout_moyen(y_test, np.ones(n), c) for c in couts],
        "regle_metier": [cout_moyen(y_test, regle_test, c) for c in couts],
        **{nom: [risque(y_test, proba, c) for c in couts] for nom, proba in probas.items()},
    })


def courbe_couts(y_test, probas, regle_test):
    """Risques pour c de 1 à 30, avec les alertes et le rappel de la logistique.

    Returns
    -------
    pandas.DataFrame
        Une ligne par valeur de c.
    """
    courbe = risque_selon_c(y_test, probas, regle_test, couts=list(range(1, 31)))
    alerte = [probas["logistique"] > s for s in courbe["seuil"]]
    courbe["part_alerte_logistique"] = [a.mean() for a in alerte]
    courbe["rappel_logistique"] = [a[y_test == 1].mean() for a in alerte]
    return courbe


def intervalles_bootstrap(y, probas, regle, groups):
    """Intervalles de confiance à 95 % par bootstrap sur les patients.

    On tire les patients avec remise, en gardant tous les séjours de chaque patient tiré.

    Parameters
    ----------
    y : numpy.ndarray
        Réalité (0 ou 1).
    probas : dict
        Probabilités de chaque modèle.
    regle : numpy.ndarray
        Décision de la règle métier.
    groups : pandas.Series
        Identifiant du patient de chaque séjour.

    Returns
    -------
    pandas.DataFrame
        Estimation et bornes à 95 % des risques, de l'AUC de chaque modèle, du gain de la
        logistique sur la règle métier et de son écart avec le gradient boosting.
    """
    patient, _ = pd.factorize(groups)
    n_patients = patient.max() + 1
    sejours_par_patient = np.bincount(patient)
    alertes = {nom: (proba > seuil_bayes(C)).astype(int) for nom, proba in probas.items()}
    couts = {nom: np.bincount(patient, weights=cout_par_sejour(y, alerte, C))
             for nom, alerte in {**alertes, "regle": regle}.items()}

    def mesures(poids):
        n = poids @ sejours_par_patient
        risques = {nom: poids @ cout / n for nom, cout in couts.items()}
        aucs = {nom: roc_auc_score(y, proba, sample_weight=poids[patient]) for nom, proba in probas.items()}
        return {
            "risque logistique (c = 10)": risques["logistique"],
            "risque gradient boosting (c = 10)": risques["gradient_boosting"],
            "risque règle métier (c = 10)": risques["regle"],
            "gain de la logistique sur la règle métier": risques["regle"] - risques["logistique"],
            "écart logistique - gradient boosting": risques["logistique"] - risques["gradient_boosting"],
            "AUC logistique": aucs["logistique"],
            "AUC gradient boosting": aucs["gradient_boosting"],
        }

    rng = np.random.default_rng(42)
    tirages = pd.DataFrame([
        mesures(np.bincount(rng.integers(0, n_patients, n_patients), minlength=n_patients))
        for _ in range(N_TIRAGES)
    ])
    return pd.DataFrame({
        "estimation": pd.Series(mesures(np.ones(n_patients, dtype=int))),
        "borne_basse_95": tirages.quantile(0.025),
        "borne_haute_95": tirages.quantile(0.975),
    })


def test_contre_cv(y_test, probas):
    """Compare les mesures du test à celles de la validation croisée.

    Returns
    -------
    pandas.DataFrame
        Validation croisée, test et différence, pour quatre mesures de chaque modèle.
    """
    cv = pd.read_csv(TABLES / "mesures_modeles.csv", index_col=0)
    lignes = []
    for nom, proba in probas.items():
        test = {
            "risque_c10": risque(y_test, proba, C),
            "roc_auc": roc_auc_score(y_test, proba),
            "brier": brier_score_loss(y_test, proba),
            "part_alerte_c10": (proba > seuil_bayes(C)).mean(),
        }
        lignes += [{"modele": nom, "mesure": mesure, "validation croisée": cv.loc[MODELES[nom], mesure], "test": valeur}
                   for mesure, valeur in test.items()]
    tableau = pd.DataFrame(lignes)
    tableau["différence"] = tableau["test"] - tableau["validation croisée"]
    return tableau


def alertes(y_test, probas, regle_test):
    """Nombre d'alertes et de réhospitalisés détectés à c = 10.

    Returns
    -------
    pandas.DataFrame
        Une ligne par modèle et une pour la règle métier.
    """
    decisions = {nom: proba > seuil_bayes(C) for nom, proba in probas.items()}
    decisions["regle_metier"] = regle_test
    lignes = []
    for nom, decision in decisions.items():
        tn, fp, fn, tp = confusion_matrix(y_test, decision).ravel()
        lignes.append({"modele": nom, "vn": tn, "fp": fp, "fn": fn, "vp": tp,
                       "part_alerte": (tp + fp) / len(y_test),
                       "rappel": tp / (tp + fn),
                       "precision": tp / (tp + fp)})
    return pd.DataFrame(lignes)


if __name__ == "__main__":
    X_test, y_test, groups_test = donnees_test()
    print(f"Test : {len(y_test)} séjours, {groups_test.nunique()} patients")

    probas = {}
    for nom, dossier in MODELES.items():
        modele = joblib.load(RESULTS_DIR / "models" / dossier / f"{dossier}_c10.joblib")
        probas[nom] = modele.predict_proba(X_test)[:, 1]

    # Règle métier : alerter si au moins une hospitalisation l'année précédente
    regle_test = (X_test["number_inpatient"] >= 1).astype(int)

    tableaux = {
        "test_risque_selon_c": risque_selon_c(y_test, probas, regle_test),
        "test_intervalles_confiance": intervalles_bootstrap(
            y_test.to_numpy(), probas, regle_test.to_numpy(), groups_test).rename_axis("mesure").reset_index(),
        "test_contre_validation_croisee": test_contre_cv(y_test, probas),
        "test_alertes": alertes(y_test, probas, regle_test),
        "test_courbe_couts": courbe_couts(y_test, probas, regle_test),
    }
    for nom, tableau in tableaux.items():
        tableau.to_csv(TABLES / f"{nom}.csv", index=False)
        print(f"\n{nom}")
        print(tableau.round(4).to_string(index=False))
    print(f"\nTableaux enregistrés dans {TABLES}")
