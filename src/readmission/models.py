"""Construction des modèles et des règles de référence."""

import pandas as pd
import numpy as np

from sklearn.preprocessing import OrdinalEncoder
from readmission.preprocessing import COLS_FINES, encodeur_cible, build_preprocessor, build_preprocessor_nb, colonnes_bayes_naif
from readmission.evaluation import scorer_cout
from readmission.split import SEED

from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from scipy.special import softmax
from sklearn.calibration import CalibratedClassifierCV

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier

from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier
# --------------------------------------------------------------------------
# Références
# --------------------------------------------------------------------------
def classe_majoritaire() -> DummyClassifier:
    """Référence qui prédit toujours la classe majoritaire.

    Returns
    -------
    DummyClassifier
        Probabilité prédite égale à la proportion de réhospitalisés en apprentissage.
    """
    return DummyClassifier(strategy="prior")

class RegleMetier(ClassifierMixin, BaseEstimator):
    """Règle métier : alerte si le patient a été hospitalisé l'année précédente.

    Parameters
    ----------
    seuil : int, default=1
        Nombre minimal d'hospitalisations (number_inpatient) qui déclenche l'alerte.
    """

    def __init__(self, seuil: int = 1):
        self.seuil = seuil

    def fit(self, X: pd.DataFrame, y=None):
        """Aucun paramètre à estimer. Renvoie l'estimateur."""
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.array:
       """Probabilité 1 si la règle alerte, 0 sinon."""
       p = (X["number_inpatient"] >= self.seuil).to_numpy(dtype=float)
       return np.column_stack((1-p, p))

    def predict(self, X: pd.DataFrame) -> np.array:
        """Décision de la règle (0 ou 1)."""
        return (self.predict_proba(X)[:, 1] >=0.5).astype(int)


# --------------------------------------------------------------------------
# Modèles
# --------------------------------------------------------------------------


                 #------------------------------------------------
                 # Logistique pénalisée (lasso, ridge, elastic-net)
                 #------------------------------------------------

def logistique(X: pd.DataFrame, 
               C: float = 1.0, 
               l1_ratio: float = 1.0,
               class_weight=None,
               n_variables: int | None = None,
               cout_selection: float = 10) -> Pipeline:

    """Régression logistique pénalisée.

    Parameters
    ----------
    X : pd.DataFrame
        Données après ``preprocess``.
    C : float, default=1.0
        Inverse de la force de pénalisation.
    l1_ratio : float, default=1.0
        0 pour ridge, 1 pour lasso, une valeur intermédiaire pour elastic-net.
    class_weight : dict, "balanced" ou None, default=None
        Poids des classes.
    n_variables : int ou None, default=None
        Si donné, sélection pas à pas ascendante de n_variables colonnes encodées.
        Elle est refaite dans chaque pli de la validation croisée.
    cout_selection : float, default=10
        Coût c utilisé par la sélection pas à pas.

    Returns
    -------
    Pipeline
        Encodage ``build_preprocessor``, sélection éventuelle, puis ``LogisticRegression``.
    """

    solver = "lbfgs" if l1_ratio == 0 else "saga"
    select = "passthrough" if n_variables is None else SequentialFeatureSelector(
        LogisticRegression(max_iter=1000),
        n_features_to_select=n_variables,
        direction="forward",
        scoring=scorer_cout(cout_selection),
        cv=3,
        n_jobs=-1)
    return Pipeline([
        ("prep", build_preprocessor(X)),
        ("select", select),
        ("clf", LogisticRegression(C = C, 
                                          solver = solver, 
                                          l1_ratio = l1_ratio, 
                                          class_weight = class_weight,
                                          max_iter = 5000,
                                          random_state = SEED)),
    ])  


                #----------------------------------------------------
                 # Forêt aléatoire
                  #----------------------------------------------------  
def random_forest(X: pd.DataFrame, 
                    n_estimators: int = 300, 
                    min_samples_leaf: int = 20,
                    max_features="sqrt", 
                    class_weight=None) -> Pipeline:
    
    """Forêt aléatoire.

    Parameters
    ----------
    X : pd.DataFrame
        Données après ``preprocess``.
    n_estimators : int, default=300
        Nombre d'arbres.
    min_samples_leaf : int, default=20
        Nombre minimal de séjours par feuille.
    max_features : "sqrt" ou float, default="sqrt"
        Part des variables tirées à chaque coupure.
    class_weight : dict, "balanced" ou None, default=None
        Poids des classes.

    Returns
    -------
    Pipeline
        Encodage ``build_preprocessor``, puis ``RandomForestClassifier``.
    """
    
    return Pipeline([
        ("prep", build_preprocessor(X)),
        ("clf", RandomForestClassifier(n_estimators = n_estimators, 
                                       min_samples_leaf = min_samples_leaf,
                                       max_features = max_features, 
                                       class_weight = class_weight,
                                       n_jobs = -1, 
                                       random_state = SEED)),
    ])




                    #----------------------------------------------------
                    # Gradient boosting
                    #----------------------------------------------------
def gradient_boosting(X: pd.DataFrame,
                      learning_rate: float = 0.05,
                      max_iter: int = 1000,
                      max_leaf_nodes: int = 31,
                      min_samples_leaf: int = 100,
                      l2_regularization: float = 1.0,
                      max_features: float = 1.0,
                      class_weight = None) -> Pipeline:

    """Gradient boosting d'arbres avec catégories natives.

    Parameters
    ----------
    X : pd.DataFrame
        Données après ``preprocess``.
    learning_rate : float, default=0.05
        Pas d'apprentissage.
    max_iter : int, default=1000
        Nombre maximal d'arbres. L'arrêt précoce fixe le nombre réel.
    max_leaf_nodes : int, default=31
        Nombre maximal de feuilles par arbre.
    min_samples_leaf : int, default=100
        Nombre minimal de séjours par feuille.
    l2_regularization : float, default=1.0
        Pénalité L2 sur les valeurs des feuilles.
    max_features : float, default=1.0
        Part des variables tirées à chaque coupure.
    class_weight : dict, "balanced" ou None, default=None
        Poids des classes.

    Returns
    -------
    Pipeline
        Codage des catégories par des entiers, codes d'origine encodés par la moyenne de la
        cible, puis ``HistGradientBoostingClassifier``.

    Notes
    -----
    Les arbres coupent directement sur des groupes de modalités, sans one-hot.
    """

    cols_fines = [c for c in COLS_FINES if c in X.columns]
    cols_cat = [c for c in X.columns if c not in X.select_dtypes("number").columns and c not in cols_fines]
    cols_num = [c for c in X.columns if c not in cols_cat and c not in cols_fines]
    prep = ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan), cols_cat),
        ("fins", encodeur_cible(), cols_fines),
        ("num", "passthrough", cols_num),
    ])
    return Pipeline([
        ("prep", prep),
        ("clf", HistGradientBoostingClassifier(categorical_features = list(range(len(cols_cat))),
                                               learning_rate = learning_rate,
                                               max_iter = max_iter,
                                               max_leaf_nodes = max_leaf_nodes,
                                               min_samples_leaf = min_samples_leaf,
                                               l2_regularization = l2_regularization,
                                               max_features = max_features,
                                               class_weight = class_weight,
                                               early_stopping = True,
                                               random_state = SEED)),
    ])



                     #----------------------------------------------------
                     # Naive Bayes
                     #----------------------------------------------------
class BayesNaifMixte(ClassifierMixin, BaseEstimator):
    """Bayes naïf mixte : loi gaussienne pour les variables numériques, loi catégorielle pour les autres.

    Parameters
    ----------
    n_num : int
        Nombre de colonnes numériques. Elles doivent être placées en premier dans X.
    var_smoothing : float, default=1e-9
        Lissage des variances de la partie gaussienne.
    alpha : float, default=1.0
        Lissage de Laplace de la partie catégorielle.
    min_categories : int, default=None
        Nombre minimal de modalités par variable catégorielle.

    Notes
    -----
    L'hypothèse naïve rend la log-vraisemblance additive. On additionne donc la partie
    gaussienne et la partie catégorielle, en retirant une fois log(pi_k), présent dans les deux.
    """

    def __init__(self, n_num=0, var_smoothing=1e-9, alpha=1.0, min_categories=None):
        self.n_num = n_num
        self.var_smoothing = var_smoothing
        self.alpha = alpha
        self.min_categories = min_categories

    def _separer(self, X):
        """Sépare X en une partie numérique et une partie catégorielle."""
        X = np.asarray(X, dtype=float)
        X_num = X[:, :self.n_num]
        X_cat = X[:, self.n_num:].astype(int)
        return X_num, X_cat

    def fit(self, X, y):
        """Estime les paramètres des deux parties sur les données d'apprentissage."""
        X_num, X_cat = self._separer(X)

        self.gaussien_ = GaussianNB(var_smoothing=self.var_smoothing)
        self.gaussien_.fit(X_num, y)

        self.categoriel_ = CategoricalNB(alpha=self.alpha, min_categories=self.min_categories)
        self.categoriel_.fit(X_cat, y)

        self.classes_ = self.gaussien_.classes_
        return self

    def predict_proba(self, X):
        """Probabilité de chaque classe, P(Y = k | X = x)."""
        X_num, X_cat = self._separer(X)

        # log(pi_k) + somme des log f_kj, pour chaque partie
        score_num = self.gaussien_.predict_joint_log_proba(X_num)
        score_cat = self.categoriel_.predict_joint_log_proba(X_cat)

        # log(pi_k) est compté dans les deux parties : on le retire une fois
        log_prior = np.log(self.gaussien_.class_prior_)
        score = score_num + score_cat - log_prior

        # Formule de Bayes : P(Y = k | x) = exp(score_k) / somme des exp(score_l)
        return softmax(score, axis=1)

    def predict(self, X):
        """Classe la plus probable (règle du maximum a posteriori)."""
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]


def bayes_naif(X: pd.DataFrame, var_smoothing: float = 1e-9, alpha: float = 1.0) -> Pipeline:
    """Bayes naïf mixte avec probabilités recalibrées.

    Parameters
    ----------
    X : pd.DataFrame
        Données après ``preprocess``.
    var_smoothing : float, default=1e-9
        Lissage des variances de la partie gaussienne.
    alpha : float, default=1.0
        Lissage de Laplace de la partie catégorielle.

    Returns
    -------
    Pipeline
        Encodage ``build_preprocessor_nb``, puis ``BayesNaifMixte`` recalibré par régression isotone.
    """
    cols_num, cols_cat = colonnes_bayes_naif(X)
    n_modalites = X[cols_cat].nunique().max() + 1   # + 1 : le code réservé aux modalités inconnues

    modele = BayesNaifMixte(
        n_num=len(cols_num),
        var_smoothing=var_smoothing,
        alpha=alpha,
        min_categories=n_modalites,
    )
    modele_calibre = CalibratedClassifierCV(modele, method="isotonic", cv=3)

    return Pipeline([
        ("prep", build_preprocessor_nb(X)),
        ("clf", modele_calibre),
    ])

                # --------------------------------------------------------------------------
                # Analyse discriminante linéaire
                # --------------------------------------------------------------------------
def lda(X: pd.DataFrame, shrinkage=None) -> Pipeline:
    """Construit l'analyse discriminante linéaire (LDA).

    Parameters
    ----------
    X : pd.DataFrame
        Données d'apprentissage après ``preprocess``.
    shrinkage : None, "auto" ou float entre 0 et 1, default=None
        Régularisation de la covariance commune. None : LDA classique, sans régularisation.
        Un réel tire la covariance vers une matrice sphérique. "auto" : valeur de Ledoit-Wolf.

    Returns
    -------
    Pipeline
        Encodage ``build_preprocessor``, puis ``LinearDiscriminantAnalysis``.

    Notes
    -----
    Chaque classe suit une loi gaussienne, avec une covariance commune. La frontière entre
    les classes est donc linéaire. Sans régularisation, le solveur ``svd`` évite d'inverser la
    covariance, qui n'est pas inversible avec nos variables (rang 127 pour 129 colonnes).
    Avec régularisation, il faut le solveur ``lsqr``.
    """
    solver = "svd" if shrinkage is None else "lsqr"
    return Pipeline([
        ("prep", build_preprocessor(X)),
        ("clf", LinearDiscriminantAnalysis(solver=solver, shrinkage=shrinkage)),
    ])


                # --------------------------------------------------------------------------
                # k plus proches voisins
                # --------------------------------------------------------------------------
def knn(X: pd.DataFrame, n_neighbors: int = 201, weights: str = "uniform") -> Pipeline:
    """Construit le classifieur des k plus proches voisins.

    Parameters
    ----------
    X : pd.DataFrame
        Données d'apprentissage après ``preprocess``.
    n_neighbors : int, default=201
        Nombre de voisins k. Un petit k donne une variance forte, un grand k un biais fort.
    weights : {"uniform", "distance"}, default="uniform"
        Poids des voisins dans le vote : identiques, ou inversement proportionnels à la distance.

    Returns
    -------
    Pipeline
        Encodage ``build_preprocessor``, puis ``KNeighborsClassifier``.

    Notes
    -----
    La probabilité estimée est la proportion de réhospitalisés parmi les k voisins.
    La distance est euclidienne, sur des variables numériques standardisées par
    ``build_preprocessor``.
    """
    return Pipeline([
        ("prep", build_preprocessor(X)),
        ("clf", KNeighborsClassifier(n_neighbors=n_neighbors, weights=weights, n_jobs=-1)),
    ])