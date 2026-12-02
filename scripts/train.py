"""Entraîne un modèle sur l'apprentissage en minimisant le risque sous un coût asymétrique (cours, séance 1).

Un faux négatif coûte c fois un faux positif. Les hyperparamètres sont choisis en validation croisée par patient
pour minimiser ce risque, et la décision suit la règle de Bayes : réhospitalisé dès que P(Y = 1 | x) > 1 / (1 + c).

Exemple : python scripts/train.py --modele logistique --cout 10
          python scripts/train.py --modele logistique --cout 10 --rapide   # grille réduite, pour vérifier que tout tourne
"""
# %%
import argparse

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, cross_val_predict

from readmission.data import RAW_DIR
from readmission.evaluation import RAPPORTS_COUT, risque, scorer_cout, seuil_bayes
from readmission.models import logistique
from readmission.split import cv_groupee, split_train_test

import warnings
warnings.filterwarnings("ignore", message="Found unknown categories", category=UserWarning)

PROCESSED = RAW_DIR.parent / "processed" / "diabetic_clean.csv"
RESULTS_DIR = RAW_DIR.parent.parent / "results"

# Métriques calculées en validation croisée, en plus du risque sous le coût choisi (qui sert au réglage)
SCORING = {"accuracy": "accuracy", "roc_auc": "roc_auc", "average_precision": "average_precision", "brier": "neg_brier_score"}


# --------------------------------------------------------------------------
# Grilles : une par modèle
# --------------------------------------------------------------------------

def grille_logistique(rapide: bool) -> list[dict]:
    """Régression logistique : ridge (lbfgs) et lasso (saga), pour plusieurs valeurs de C."""
    C = [0.1] if rapide else [0.01, 0.1, 1.0]
    return [
        {"clf__C": C, "clf__l1_ratio": [0.0], "clf__solver": ["lbfgs"]},   # ridge
        {"clf__C": C, "clf__l1_ratio": [1.0], "clf__solver": ["saga"]},    # lasso
    ]


# Modèles disponibles : nom -> (fonction qui construit le modèle, fonction qui donne sa grille).
# On ajoutera ici les autres modèles, un par un.
MODELES = {
    "logistique": (logistique, grille_logistique),
}

# %%
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entraîne et règle un modèle.")
    parser.add_argument("--modele", choices=list(MODELES), default="logistique", help="modèle à entraîner")
    parser.add_argument("--cout", type=float, default=10, help="c : coût d'un faux négatif (un faux positif coûte 1)")
    parser.add_argument("--rapide", action="store_true", help="grille réduite")
    args = parser.parse_args()
    nom, c = args.modele, args.cout
    suffixe = f"{nom}_c{c:g}"

    # 1. Données et découpage par patient : le test n'est pas utilisé ici
    df = pd.read_csv(PROCESSED, keep_default_na=False)
    y, groups = df["readmitted_30d"], df["patient_nbr"]
    X = df.drop(columns=["readmitted_30d", "patient_nbr"])
    X_train, _, y_train, _, groups_train, _ = split_train_test(X, y, groups)
    cv = cv_groupee()

    # 2. Réglage des hyperparamètres : minimiser le risque sous le coût c, en validation croisée par patient
    construire, grille = MODELES[nom]
    print(f"Réglage : {nom}, c = {c:g} (seuil de Bayes {seuil_bayes(c):.3f})")
    gs = GridSearchCV(construire(X_train),
                      grille(args.rapide),
                      cv=cv,
                      scoring={"risque": scorer_cout(c), **SCORING},
                      refit="risque",
                      n_jobs=1)
    print(" training ...")
    gs.fit(X_train, y_train, groups=groups_train)

    i = gs.best_index_
    resultats = pd.DataFrame([{"modele": nom, "c": c, "meilleurs_parametres": gs.best_params_,
                               "risque_cv": -gs.cv_results_["mean_test_risque"][i],
                               **{m: gs.cv_results_[f"mean_test_{m}"][i] for m in SCORING}}])

    # 3. Probabilités hors-pli du modèle retenu -> risque de la règle de Bayes pour chaque valeur de c
    print("Calcul des probabilités hors-pli sur l'apprentissage ...")
    proba = cross_val_predict(
        estimator=clone(gs.best_estimator_),
        X=X_train,
        y=y_train,
        groups=groups_train,
        cv=cv,
        method="predict_proba")[:, 1]
    risques = pd.DataFrame([{"modele": nom, "c": c_k, "seuil_bayes": seuil_bayes(c_k),
                             "risque_cv": risque(y_train, proba, c_k)}
                            for c_k in RAPPORTS_COUT])

    # 4. Enregistrement : résultats de validation croisée, risques, modèle ajusté sur tout l'apprentissage
    (RESULTS_DIR / "tables").mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "models").mkdir(parents=True, exist_ok=True)
    resultats.to_csv(RESULTS_DIR / "tables" / f"cv_{suffixe}.csv", index=False)
    risques.to_csv(RESULTS_DIR / "tables" / f"risques_{suffixe}.csv", index=False)
    joblib.dump(gs.best_estimator_, RESULTS_DIR / "models" / f"{suffixe}.joblib")

    print(resultats.round(3).to_string(index=False))
    print(risques.round(3).to_string(index=False))

# %%
