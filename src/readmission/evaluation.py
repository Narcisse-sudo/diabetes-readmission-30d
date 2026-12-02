"""Évaluation : rappel, précision, F1, aire sous la courbe précision-rappel, coût moyen, matrices de confusion."""


import numpy as np
from sklearn.metrics import make_scorer

# Valeurs de c étudiées : un faux négatif coûte c fois un faux positif
RAPPORTS_COUT = [1, 5, 10, 20]


def cout_moyen(y_true, y_pred, c: float) -> float:
    """Risque empirique sous le coût asymétrique : (c x faux négatifs + faux positifs) / n."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    fn = np.sum((y_true == 1) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    return (c * fn + fp) / len(y_true)


def seuil_bayes(c: float) -> float:
    """Seuil de la règle de Bayes : décider 1 dès que P(Y = 1 | x) > 1 / (1 + c)."""
    return 1 / (1 + c)


def risque(y_true, proba, c: float) -> float:
    """Coût moyen des décisions prises avec la règle de Bayes (seuil 1 / (1 + c))."""
    return cout_moyen(y_true, (np.asarray(proba) > seuil_bayes(c)).astype(int), c)


def scorer_cout(c: float):
    """"""
    return make_scorer(risque, greater_is_better=False, response_method="predict_proba", c=c)
