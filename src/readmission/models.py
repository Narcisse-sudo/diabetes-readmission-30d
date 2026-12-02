"""Références (classe majoritaire, règle métier) et modèles :  logistique, gradient boosting, forêts aléatoires."""

import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from readmission.preprocessing import build_preprocessor, COLS_COMPTAGES, BINAIRES
from readmission.split import SEED

# --------------------------------------------------------------------------
# Références
# --------------------------------------------------------------------------
def classe_majoritaire() -> DummyClassifier:
    """Classe majoritaire toujours prédite"""
    return DummyClassifier(strategy="prior")

class RegleMetier(ClassifierMixin, BaseEstimator):
    """Règle métier : à risque si au moins une hospitalisation l'année précédente (number_inpatient >= 1)."""

    def __init__(self, seuil: int = 1):
        self.seuil = seuil

    def fit(self, X: pd.DataFrame, y=None):   
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.array:
       p = (X["number_inpatient"] >= self.seuil).to_numpy(dtype=float)
       return np.column_stack((1-p, p))

    def predict(self, X: pd.DataFrame) -> np.array:
        return (self.predict_proba(X)[:, 1] >=0.5).astype(int)


# --------------------------------------------------------------------------
# Modèles
# --------------------------------------------------------------------------
def logistique(X: pd.DataFrame, 
               C: float = 1.0, 
               l1_ratio: float = 1.0, 
               class_weight=None) -> Pipeline:
    
    """Régression logistique pénalisée : l1_ratio = 0 -> ridge, 1 -> lasso, entre les deux -> elastic-net."""
    
    solver = "lbfgs" if l1_ratio == 0 else "saga"
    return Pipeline([
        ("prep", build_preprocessor(X)),
        ("clf", LogisticRegression(C = C, 
                                          solver = solver, 
                                          l1_ratio = l1_ratio, 
                                          class_weight = class_weight,
                                          max_iter = 5000,
                                          random_state = SEED)),
    ])  


def foret_aleatoire(X: pd.DataFrame, 
                    n_estimators: int = 300, 
                    min_samples_leaf: int = 20,
                    max_features="sqrt", 
                    class_weight=None) -> Pipeline:
    
    """Forêt aléatoire."""
    
    return Pipeline([
        ("prep", build_preprocessor(X)),
        ("clf", RandomForestClassifier(n_estimators = n_estimators, 
                                       min_samples_leaf = min_samples_leaf,
                                       max_features = max_features, 
                                       class_weight = class_weight,
                                       n_jobs = -1, 
                                       random_state = SEED)),
    ])


def gradient_boosting(X: pd.DataFrame, 
                      learning_rate: float = 0.05, 
                      max_iter: int = 300, 
                      max_leaf_nodes: int = 31, 
                      class_weight = None) -> Pipeline:
    
    """Gradient boosting """

    return Pipeline([
        ("prep", build_preprocessor(X).set_params(sparse_threshold=0)),
        ("clf", HistGradientBoostingClassifier(learning_rate = learning_rate,
                                               max_iter = max_iter,
                                               max_leaf_nodes = max_leaf_nodes, 
                                               class_weight = class_weight,
                                               early_stopping = True, 
                                               random_state = SEED)),
    ])