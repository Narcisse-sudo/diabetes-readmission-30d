

"""Réglage des hyperparamètres par validation croisée groupée et enregistrement des résultats."""

import warnings

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, cross_val_predict

from readmission.data import RAW_DIR
from readmission.evaluation import RAPPORTS_COUT, risque, scorer_cout, seuil_bayes, regle_un_ecart_type
from readmission.models import bayes_naif, logistique, random_forest, gradient_boosting, lda, knn
from readmission.split import cv_groupee, split_train_test

warnings.filterwarnings("ignore", message="Found unknown categories", category=UserWarning)

PROCESSED = RAW_DIR.parent / "processed" / "diabetic_clean.csv"
RESULTS_DIR = RAW_DIR.parent.parent / "results"

# Métriques 
SCORING = {"accuracy": "accuracy", "roc_auc": "roc_auc", "average_precision": "average_precision",
           "brier": "neg_brier_score"}


# --------------------------------------------------------------------------
# Grilles, une par modèle
# --------------------------------------------------------------------------

def grille_logistique(rapide: bool = False) -> list[dict]:
    """Régression logistique : ridge (lbfgs), lasso et elastic-net (saga), pour plusieurs valeurs de C."""
    C = [0.1] if rapide else [0.01, 0.1, 1.0]
    l1_mix = [0.5] if rapide else [0.25, 0.5, 0.75]
    return [
        {"clf__C": C, 
         "clf__l1_ratio": [0.0], 
         "clf__solver": ["lbfgs"]
         },   # ridge
        {"clf__C": C,
          "clf__l1_ratio": [1.0], 
          "clf__solver": ["saga"]
          },    # lasso
        {"clf__C": C, 
         "clf__l1_ratio": l1_mix, 
         "clf__solver": ["saga"]
         }   # elastic-net
    ]


def grille_random_forest(rapide: bool = False) -> dict:
    """Forêt aléatoire : taille minimale des feuilles et part des variables tirées à chaque 
    coupure. Grille orientée vers des feuilles plus grandes pour limiter le surapprentissage."""
    if rapide:
        return {"clf__min_samples_leaf": [200], 
                "clf__max_features": [0.3]
                }
    return {"clf__min_samples_leaf": [30, 100, 200, 500],
            "clf__max_features": ["sqrt", 0.3]
            }


def grille_gradient_boosting(rapide: bool = False) -> dict:
    """Gradient boosting : taille des arbres, taille des feuilles, pénalité L2 et
    part des variables tirées à chaque coupure. Grille orientée vers des arbres
    plus petits et plus pénalisés pour limiter le surapprentissage.
    """
    if rapide:
        return {"clf__max_leaf_nodes": [15],
                "clf__min_samples_leaf": [200],
                "clf__l2_regularization": [5.0], 
                 "clf__max_features": [0.5]
                }
    return {"clf__learning_rate": [0.05],
           "clf__max_leaf_nodes": [7, 15, 31],
            "clf__min_samples_leaf": [100, 200, 500], 
            "clf__l2_regularization": [1.0, 5.0, 10.0],
            "clf__max_features": [0.5, 1.0]
            }


def grille_bayes_naif(rapide: bool = False) -> dict:
    """Bayes naïf : lissage des variances (partie gaussienne) et lissage de Laplace (partie catégorielle)."""
    if rapide:
        return {"clf__estimator__var_smoothing": [1e-3],
                "clf__estimator__alpha": [10.0]
                }
    return {"clf__estimator__var_smoothing": [1e-9, 1e-3, 1e-1],
            "clf__estimator__alpha": [0.1, 1.0, 10.0]
            }


def grille_lda(rapide: bool = False) -> dict:
    """LDA : régularisation de la covariance commune (None : LDA classique, "auto" : Ledoit-Wolf)."""
    if rapide:
        return {"clf__shrinkage": [None]}
    return {"clf__shrinkage": [None, "auto", 0.1, 0.5]}

def grille_knn(rapide: bool = False) -> dict:
    """k plus proches voisins : nombre de voisins k."""
    if rapide:
        return {"clf__n_neighbors": [401]}
    return {"clf__n_neighbors": [101, 201, 401, 801]}

# Modèles 
MODELES = {
    "logistique": (logistique, grille_logistique),
    "random_forest": (random_forest, grille_random_forest),
    "gradient_boosting": (gradient_boosting, grille_gradient_boosting),
    "bayes_naif": (bayes_naif, grille_bayes_naif),
    "lda": (lda, grille_lda),
    "knn": (knn, grille_knn),
}


# --------------------------------------------------------------------------
# Données
# --------------------------------------------------------------------------

def donnees_apprentissage():
    """Relit les données pré-traitées et renvoie la partie apprentissage.

    Returns
    -------
    X_train : pd.DataFrame
        Variables explicatives.
    y_train : pd.Series
        Cible.
    groups_train : pd.Series
        Identifiant du patient de chaque séjour.
    """
    df = pd.read_csv(PROCESSED, keep_default_na=False)
    y, groups = df["readmitted_30d"], df["patient_nbr"]
    X = df.drop(columns=["readmitted_30d", "patient_nbr"])
    X_train, _, y_train, _, groups_train, _ = split_train_test(X, y, groups)
    return X_train, y_train, groups_train


# --------------------------------------------------------------------------
# Entraînement
# --------------------------------------------------------------------------

def fit_model(nom: str = "logistique",
              c: float = 10,
              grille: list[dict] | dict | None = None,
              rapide: bool = False,
              enregistrer: bool = True,
              n_jobs: int = 1,
              un_ecart_type: bool = False) -> dict:
    """Règle un modèle par validation croisée groupée et enregistre les résultats.

    Parameters
    ----------
    nom : str, default="logistique"
        Clé du dictionnaire ``MODELES``.
    c : float, default=10
        Coût d'un faux négatif. Un faux positif coûte 1.
    grille : dict, list of dict ou None, default=None
        Grille d'hyperparamètres. Si None, grille par défaut du modèle.
    rapide : bool, default=False
        Utilise la grille réduite.
    enregistrer : bool, default=True
        Enregistre les tableaux et le modèle dans results/models/<nom>/.
    n_jobs : int, default=1
        Nombre de cœurs utilisés par ``GridSearchCV``.
    un_ecart_type : bool, default=False
        Si True, le réglage est choisi par la règle d'un écart-type. Si False, c'est celui
        de plus petit risque.

    Returns
    -------
    dict
        ``gs`` (GridSearchCV ajusté), ``grille_cv`` (mesures de chaque réglage),
        ``resultats`` (mesures du réglage retenu), ``risques`` (risque hors-pli selon c)
        et ``proba`` (probabilités hors-pli sur l'apprentissage).
    """
    construire, grille_defaut = MODELES[nom]
    if grille is None:
        grille = grille_defaut(rapide)
    suffixe = f"{nom}_c{c:g}"

    
    X_train, y_train, groups_train = donnees_apprentissage()
    cv = cv_groupee()

    # Réglage des hyperparamètres : minimiser le risque sous le coût c
    print(f"Réglage : {nom}, c = {c:g} (seuil de Bayes {seuil_bayes(c):.3f})")
    gs = GridSearchCV(
        param_grid=grille, 
        estimator=construire(X_train), 
        cv=cv,
        scoring={"risque": scorer_cout(c), **SCORING},
        refit=regle_un_ecart_type if un_ecart_type else "risque", 
        return_train_score=True, 
        n_jobs=n_jobs)
    
    gs.fit(X_train, y_train, groups=groups_train)

    cv_res = pd.DataFrame(gs.cv_results_)
    grille_cv = pd.DataFrame({"parametres": cv_res["params"],
                              "risque_cv": -cv_res["mean_test_risque"],
                              "risque_train": -cv_res["mean_train_risque"],
                              **{m: cv_res[f"mean_test_{m}"] for m in SCORING},
                              **{f"{m}_train": cv_res[f"mean_train_{m}"] for m in SCORING}})
    
    grille_cv["brier"] = -grille_cv["brier"]            
    grille_cv["brier_train"] = -grille_cv["brier_train"]
    grille_cv["retenu"] = grille_cv.index == gs.best_index_
    grille_cv = grille_cv.sort_values("risque_cv").reset_index(drop=True)

    resultats = pd.DataFrame([{
        "modele": nom, 
        "c": c, 
        "meilleurs_parametres": gs.best_params_,
        **grille_cv[grille_cv["retenu"]].drop(columns=["parametres", "retenu"]).iloc[0].to_dict()
        }])

    
    print("Calcul des probabilités hors-pli sur l'apprentissage ...")
    proba = cross_val_predict(
        clone(gs.best_estimator_), 
        X_train, 
        y_train, 
        groups=groups_train,
        cv=cv, 
        method="predict_proba")[:, 1]
    
    risques = pd.DataFrame([{"modele": nom, "c": c_k, "seuil_bayes": seuil_bayes(c_k),
                             "risque_cv": risque(y_train, proba, c_k)}
                            for c_k in RAPPORTS_COUT])

    
    if enregistrer:
        dossier = RESULTS_DIR / "models" / nom
        dossier.mkdir(parents=True, exist_ok=True)
        grille_cv.to_csv(dossier / f"grille_{suffixe}.csv", index=False)
        resultats.to_csv(dossier / f"cv_{suffixe}.csv", index=False)
        risques.to_csv(dossier / f"risques_{suffixe}.csv", index=False)
        joblib.dump(gs.best_estimator_, dossier / f"{suffixe}.joblib")
        print(f"Résultats enregistrés dans {dossier}")

    return {"gs": gs, "grille_cv": grille_cv, "resultats": resultats, "risques": risques, "proba": proba}
