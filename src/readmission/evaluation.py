"""Évaluation sous un coût asymétrique.

Un faux négatif coûte c fois un faux positif. La règle de Bayes décide « réhospitalisé »
dès que P(Y = 1 | X = x) > 1 / (1 + c) : le seuil se déduit du coût, il n'est pas cherché.
Le risque est le coût moyen des décisions ; il sert à régler les hyperparamètres.
"""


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
    decision = (np.asarray(proba) > seuil_bayes(c)).astype(int)
    return cout_moyen(y_true, decision, c)      
    


def scorer_cout(c: float):
    """Scorer scikit-learn du risque sous le coût c (à minimiser), pour GridSearchCV."""
    return make_scorer(score_func=risque, greater_is_better=False, response_method="predict_proba", c=c)

def regle_un_ecart_type(cv_results: dict) -> int:
    """Règle d'un écart-type pour GridSearchCV .

    Les réglages dont le risque en validation est à moins d'une erreur standard du meilleur
    sont jugés équivalents. Parmi eux, on garde celui dont l'écart entre risque en validation
    et risque en apprentissage est le plus petit, c'est-à-dire celui qui sur-apprend le moins.
    """
    risque_cv = -np.asarray(cv_results["mean_test_risque"])
    risque_train = -np.asarray(cv_results["mean_train_risque"])
    n_plis = sum(1 for cle in cv_results if cle.startswith("split") and cle.endswith("_test_risque"))
    erreur_std = np.asarray(cv_results["std_test_risque"]) / np.sqrt(n_plis)

    meilleur = np.argmin(risque_cv)
    candidats = np.flatnonzero(risque_cv <= risque_cv[meilleur] + erreur_std[meilleur])
    ecart = risque_cv[candidats] - risque_train[candidats]
    return int(candidats[np.argmin(ecart)])