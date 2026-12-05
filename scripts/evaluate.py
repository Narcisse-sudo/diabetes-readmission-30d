"""Évaluation du modèle retenu sur le jeu de test.

Usage
-----
    uv run python scripts/evaluate.py

Entrées : data/processed/diabetic_clean.csv et
results/models/gradient_boosting/gradient_boosting_c10.joblib.
Sorties : test_risque_selon_c.csv, test_intervalles_confiance.csv et
test_contre_validation_croisee.csv, dans results/tables/.
"""

import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, confusion_matrix, roc_auc_score

from readmission.evaluation import RAPPORTS_COUT, cout_moyen, seuil_bayes
from readmission.split import split_train_test
from readmission.training import PROCESSED, RESULTS_DIR

warnings.filterwarnings("ignore", message="Found unknown categories", category=UserWarning)

TABLES = RESULTS_DIR / "tables"
MODELE = RESULTS_DIR / "models" / "gradient_boosting" / "gradient_boosting_c10.joblib"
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


def risque_selon_c(y_test, proba_test, regle_test):
    """Risque du modèle et des trois règles simples pour chaque valeur de c.

    Returns
    -------
    pandas.DataFrame
        Une ligne par valeur de c.
    """
    n = len(y_test)
    return pd.DataFrame({
        "c": RAPPORTS_COUT,
        "seuil": [seuil_bayes(c) for c in RAPPORTS_COUT],
        "jamais_alerter": [cout_moyen(y_test, np.zeros(n), c) for c in RAPPORTS_COUT],
        "toujours_alerter": [cout_moyen(y_test, np.ones(n), c) for c in RAPPORTS_COUT],
        "regle_metier": [cout_moyen(y_test, regle_test, c) for c in RAPPORTS_COUT],
        "gradient_boosting": [cout_moyen(y_test, (proba_test > seuil_bayes(c)).astype(int), c)
                              for c in RAPPORTS_COUT],
    })


def intervalles_bootstrap(y, proba, alerte, regle, groups):
    """Intervalles de confiance à 95 % par bootstrap sur les patients.

    On tire les patients avec remise, en gardant tous les séjours de chaque patient tiré.

    Parameters
    ----------
    y, proba, alerte, regle : numpy.ndarray
        Réalité, probabilité du modèle, décision du modèle et décision de la règle métier.
    groups : pandas.Series
        Identifiant du patient de chaque séjour.

    Returns
    -------
    pandas.DataFrame
        Estimation et bornes à 95 % pour le risque du modèle, celui de la règle métier,
        le gain du modèle sur la règle et l'AUC.
    """
    cout_modele = cout_par_sejour(y, alerte, C)
    cout_regle = cout_par_sejour(y, regle, C)

    patient, _ = pd.factorize(groups)
    n_patients = patient.max() + 1
    sejours_par_patient = np.bincount(patient)
    cout_modele_patient = np.bincount(patient, weights=cout_modele)
    cout_regle_patient = np.bincount(patient, weights=cout_regle)

    rng = np.random.default_rng(42)
    tirages = []
    for _ in range(N_TIRAGES):
        poids = np.bincount(rng.integers(0, n_patients, n_patients), minlength=n_patients)
        n = poids @ sejours_par_patient
        risque_modele = poids @ cout_modele_patient / n
        risque_regle = poids @ cout_regle_patient / n
        auc = roc_auc_score(y, proba, sample_weight=poids[patient])
        tirages.append([risque_modele, risque_regle, risque_regle - risque_modele, auc])
    tirages = np.array(tirages)

    estimation = [cout_modele.mean(),
                  cout_regle.mean(),
                  cout_regle.mean() - cout_modele.mean(),
                  roc_auc_score(y, proba)]
    return pd.DataFrame({
        "estimation": estimation,
        "borne_basse_95": np.percentile(tirages, 2.5, axis=0),
        "borne_haute_95": np.percentile(tirages, 97.5, axis=0),
    }, index=["risque gradient boosting (c = 10)", "risque règle métier (c = 10)",
              "gain sur la règle métier", "AUC gradient boosting"])


def test_contre_cv(y_test, proba_test, alerte_test):
    """Compare les mesures du test à celles de la validation croisée.

    Returns
    -------
    pandas.DataFrame
        Validation croisée, test et différence pour quatre mesures.
    """
    cv = pd.read_csv(TABLES / "mesures_modeles.csv", index_col=0).loc["gradient_boosting"]
    tableau = pd.DataFrame({
        "validation croisée": [cv["risque_c10"], cv["roc_auc"], cv["brier"], cv["part_alerte_c10"]],
        "test": [cout_moyen(y_test, alerte_test, C),
                 roc_auc_score(y_test, proba_test),
                 brier_score_loss(y_test, proba_test),
                 alerte_test.mean()],
    }, index=["risque (c = 10)", "AUC", "Brier", "part des séjours en alerte"])
    tableau["différence"] = tableau["test"] - tableau["validation croisée"]
    return tableau


if __name__ == "__main__":
    X_test, y_test, groups_test = donnees_test()
    print(f"Test : {len(y_test)} séjours, {groups_test.nunique()} patients")

    modele = joblib.load(MODELE)
    proba_test = modele.predict_proba(X_test)[:, 1]
    alerte_test = (proba_test > seuil_bayes(C)).astype(int)

    # Règle métier : alerter si au moins une hospitalisation l'année précédente
    regle_test = (X_test["number_inpatient"] >= 1).astype(int)

    risques = risque_selon_c(y_test, proba_test, regle_test)
    risques.to_csv(TABLES / "test_risque_selon_c.csv", index=False)
    print(risques.round(3).to_string(index=False))

    intervalles = intervalles_bootstrap(y_test.to_numpy(), proba_test, alerte_test,
                                        regle_test.to_numpy(), groups_test)
    intervalles.to_csv(TABLES / "test_intervalles_confiance.csv")
    print(intervalles.round(4).to_string())

    comparaison = test_contre_cv(y_test, proba_test, alerte_test)
    comparaison.to_csv(TABLES / "test_contre_validation_croisee.csv")
    print(comparaison.round(4).to_string())

    tn, fp, fn, tp = confusion_matrix(y_test, alerte_test).ravel()
    print(f"Réhospitalisés détectés : {tp} sur {tp + fn} ({tp / (tp + fn):.1%})")
    print(f"Alertes justifiées : {tp / (tp + fp):.1%}")
    print(f"Tableaux enregistrés dans {TABLES}")
