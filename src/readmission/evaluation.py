"""Mesures d'évaluation sous un coût asymétrique.

Un faux négatif coûte c et un faux positif coûte 1. La règle de Bayes alerte dès que
P(Y = 1 | X = x) > 1 / (1 + c). Le risque est le coût moyen des décisions par séjour.
"""


import numpy as np
from sklearn.metrics import make_scorer

# Valeurs de c étudiées : un faux négatif coûte c fois un faux positif
RAPPORTS_COUT = [1, 5, 10, 20]


def cout_moyen(y_true, y_pred, c: float) -> float:
    """Coût moyen des décisions sous le coût asymétrique.

    Parameters
    ----------
    y_true : array-like
        Réalité (0 ou 1).
    y_pred : array-like
        Décision (0 ou 1).
    c : float
        Coût d'un faux négatif. Un faux positif coûte 1.

    Returns
    -------
    float
        (c x faux négatifs + faux positifs) / n.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    fn = np.sum((y_true == 1) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    return (c * fn + fp) / len(y_true)


def seuil_bayes(c: float) -> float:
    """Seuil de la règle de Bayes.

    Parameters
    ----------
    c : float
        Coût d'un faux négatif.

    Returns
    -------
    float
        1 / (1 + c). On alerte dès que P(Y = 1 | x) dépasse ce seuil.
    """
    return 1 / (1 + c)


def risque(y_true, proba, c: float) -> float:
    """Risque des décisions prises par la règle de Bayes.

    Parameters
    ----------
    y_true : array-like
        Réalité (0 ou 1).
    proba : array-like
        Probabilité estimée de réhospitalisation.
    c : float
        Coût d'un faux négatif.

    Returns
    -------
    float
        Coût moyen quand on alerte dès que la probabilité dépasse 1 / (1 + c).
    """
    decision = (np.asarray(proba) > seuil_bayes(c)).astype(int)
    return cout_moyen(y_true, decision, c)      
    


def scorer_cout(c: float):
    """Scorer scikit-learn du risque, pour ``GridSearchCV``.

    Parameters
    ----------
    c : float
        Coût d'un faux négatif.

    Returns
    -------
    callable
        Scorer qui renvoie l'opposé du risque, à maximiser.
    """
    return make_scorer(score_func=risque, greater_is_better=False, response_method="predict_proba", c=c)

def regle_un_ecart_type(cv_results: dict) -> int:
    """Choix du réglage par la règle d'un écart-type, à passer à ``refit`` de ``GridSearchCV``.

    Parameters
    ----------
    cv_results : dict
        Attribut ``cv_results_`` de ``GridSearchCV``, avec le score « risque »
        en validation et en apprentissage.

    Returns
    -------
    int
        Indice du réglage retenu.

    Notes
    -----
    Les réglages dont le risque en validation est à moins d'une erreur standard du
    meilleur sont jugés équivalents. Parmi eux, on garde celui dont l'écart entre le
    risque en validation et le risque en apprentissage est le plus petit.
    """
    risque_cv = -np.asarray(cv_results["mean_test_risque"])
    risque_train = -np.asarray(cv_results["mean_train_risque"])
    n_plis = sum(1 for cle in cv_results if cle.startswith("split") and cle.endswith("_test_risque"))
    erreur_std = np.asarray(cv_results["std_test_risque"]) / np.sqrt(n_plis)

    meilleur = np.argmin(risque_cv)
    candidats = np.flatnonzero(risque_cv <= risque_cv[meilleur] + erreur_std[meilleur])
    ecart = risque_cv[candidats] - risque_train[candidats]
    return int(candidats[np.argmin(ecart)])