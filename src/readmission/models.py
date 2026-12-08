"""Références (classe majoritaire, règle métier) et modèles : Bayes naïf, LDA, k-PPV, arbres, forêts aléatoires."""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier


class RegleMetier(BaseEstimator, ClassifierMixin):
    """Règle métier : prédit une réhospitalisation si le patient a été hospitalisé
    au moins `seuil` fois l'année précédente (number_inpatient >= seuil).

    Le score renvoyé est number_inpatient lui-même : plus il est grand, plus le risque est élevé.
    """

    def __init__(self, seuil: int = 1):
        self.seuil = seuil

    def fit(self, X, y=None):
        self.classes_ = np.array([0, 1])
        return self

    def predict(self, X):
        return (X["number_inpatient"].to_numpy() >= self.seuil).astype(int)

    def score_risque(self, X):
        return X["number_inpatient"].to_numpy()


def classe_majoritaire() -> DummyClassifier:
    """Prédit toujours « pas de réhospitalisation »."""
    return DummyClassifier(strategy="most_frequent")


# --------------------------------------------------------------------------
# Régression logistique
# --------------------------------------------------------------------------

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Variables traitées comme catégorielles même si elles sont numériques :
# - age : la relation avec le logit du risque n'est pas linéaire (notebook 02)
CAT_FORCEES = ["age"]


def colonnes(X):
    """Sépare les colonnes numériques et catégorielles (age compté comme catégorielle)."""
    texte = X.select_dtypes(exclude="number").columns
    cat = [c for c in X.columns if c in texte or c in CAT_FORCEES]
    num = [c for c in X.columns if c not in cat]
    return num, cat


def preparation(X) -> ColumnTransformer:
    """Numériques centrées-réduites, catégorielles en indicatrices (one-hot).

    Ajusté dans chaque pli de validation croisée -> pas de fuite d'information.
    """
    num, cat = colonnes(X)
    return ColumnTransformer([
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False), cat),
    ])


def regression_logistique(X, C: float = 1.0, penalite: str = "ridge") -> Pipeline:
    """Régression logistique pénalisée, classes pondérées pour compenser les 11 % de positifs.

    penalite="ridge" : pénalité L2, réduit tous les coefficients sans les annuler
    penalite="lasso" : pénalité L1, met à zéro les coefficients des variables peu utiles
    C : inverse de la force de la pénalité (petit C = pénalité forte)

    Depuis scikit-learn 1.8, le type de pénalité se règle avec l1_ratio
    (0 = L2/Ridge, 1 = L1/Lasso) et non plus avec l'argument penalty.
    """
    if penalite == "ridge":
        clf = LogisticRegression(C=C, l1_ratio=0, class_weight="balanced", max_iter=2000)
    elif penalite == "lasso":
        clf = LogisticRegression(C=C, l1_ratio=1, solver="liblinear", class_weight="balanced", max_iter=2000)
    else:
        raise ValueError("penalite doit valoir 'ridge' ou 'lasso'")
    return Pipeline([("prep", preparation(X)), ("clf", clf)])


# --------------------------------------------------------------------------
# Analyse discriminante linéaire (LDA)
# --------------------------------------------------------------------------

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis


def lda(X, shrinkage=None) -> Pipeline:
    """LDA avec les deux classes à égalité (priors 50/50), comme la pondération de la logistique.

    shrinkage=None   : LDA classique (solveur svd)
    shrinkage="auto" : LDA régularisée (Ledoit-Wolf), plus stable avec beaucoup d'indicatrices
    """
    if shrinkage is None:
        clf = LinearDiscriminantAnalysis(solver="svd", priors=[0.5, 0.5])
    else:
        clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage=shrinkage, priors=[0.5, 0.5])
    return Pipeline([("prep", preparation(X)), ("clf", clf)])
