"""Critère de choix des modèles, règle métier, règle d'un écart-type et Bayes naïf mixte."""

import numpy as np
import pandas as pd
import pytest
from sklearn.naive_bayes import GaussianNB

from readmission.evaluation import cout_moyen, regle_un_ecart_type, risque, seuil_bayes
from readmission.models import BayesNaifMixte, RegleMetier


def test_seuil_de_bayes():
    assert seuil_bayes(10) == pytest.approx(1 / 11)
    assert seuil_bayes(1) == pytest.approx(0.5)


def test_cout_moyen_calcule_a_la_main():
    y = [1, 1, 0, 0, 0, 1]
    decision = [0, 0, 1, 1, 1, 1]
    assert cout_moyen(y, decision, c=10) == pytest.approx((2 * 10 + 3) / 6)


def test_risque_applique_le_seuil_de_bayes():
    y = [1, 0, 1, 0]
    proba = [0.05, 0.5, 0.2, 0.01]
    assert risque(y, proba, c=10) == pytest.approx((10 + 1) / 4)


def test_regle_metier():
    X = pd.DataFrame({"number_inpatient": [0, 1, 3]})
    regle = RegleMetier().fit(X)
    assert regle.predict(X).tolist() == [0, 1, 1]


def test_regle_un_ecart_type_choisit_le_reglage_qui_sur_apprend_le_moins():
    risque_cv = np.array([0.750, 0.752, 0.800])
    risque_train = np.array([0.700, 0.750, 0.790])
    erreur_std = 0.01
    cv_results = {
        "mean_test_risque": -risque_cv,          
        "mean_train_risque": -risque_train,
        "std_test_risque": np.full(3, erreur_std * np.sqrt(5)),
    }
    for i in range(5):
        cv_results[f"split{i}_test_risque"] = -risque_cv
    assert regle_un_ecart_type(cv_results) == 1


def test_bayes_naif_mixte_sans_information_categorielle_egale_gaussien():
    rng = np.random.default_rng(0)
    X_num = rng.normal(size=(200, 2))
    y = (X_num[:, 0] + rng.normal(size=200) > 0).astype(int)
    X = np.column_stack([X_num, np.zeros(200)])

    mixte = BayesNaifMixte(n_num=2).fit(X, y)
    gaussien = GaussianNB().fit(X_num, y)

    np.testing.assert_allclose(mixte.predict_proba(X), gaussien.predict_proba(X_num))


def test_bayes_naif_mixte_donne_des_probabilites():
    rng = np.random.default_rng(1)
    X = np.column_stack([rng.normal(size=100), rng.integers(0, 3, 100)])
    y = rng.integers(0, 2, 100)
    proba = BayesNaifMixte(n_num=1).fit(X, y).predict_proba(X)
    assert ((proba >= 0) & (proba <= 1)).all()
    np.testing.assert_allclose(proba.sum(axis=1), 1)
