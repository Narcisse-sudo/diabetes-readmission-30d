"""Réglage des hyperparamètres par validation croisée groupée et enregistrement des résultats.

Le réglage retenu est celui de plus petit risque moyen en validation croisée. La logistique,
le Bayes naïf, la LDA et les k plus proches voisins sont réglés sur une grille. La forêt
aléatoire et le gradient boosting, qui ont plus d'hyperparamètres, sont réglés par
optimisation bayésienne (Optuna, algorithme TPE).
"""

import ast
import time
import warnings
from datetime import datetime

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import ParameterGrid, cross_validate

from readmission.data import RAW_DIR
from readmission.evaluation import RAPPORTS_COUT, risque, scorer_cout, seuil_bayes
from readmission.models import bayes_naif, logistique, random_forest, gradient_boosting, lda, knn
from readmission.split import SEED, cv_groupee, split_train_test

warnings.filterwarnings("ignore", message="Found unknown categories", category=UserWarning)

PROCESSED = RAW_DIR.parent / "processed" / "diabetic_clean.csv"
RESULTS_DIR = RAW_DIR.parent.parent / "results"

# Métriques
SCORING = {"accuracy": "accuracy", "roc_auc": "roc_auc", "average_precision": "average_precision",
           "brier": "neg_brier_score"}

# Nombre d'essais de l'optimisation bayésienne
N_ESSAIS = {"random_forest": 50, "gradient_boosting": 100}


# --------------------------------------------------------------------------
# Grilles (modèles à un ou deux hyperparamètres)
# --------------------------------------------------------------------------

def grille_logistique(rapide: bool = False) -> list[dict]:
    """Régression logistique : ridge (lbfgs), puis lasso et elastic-net (saga), sur neuf valeurs de C."""
    C = [0.1] if rapide else [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
    l1 = [0.5] if rapide else [0.25, 0.5, 0.75, 1.0]
    return [
        {"clf__C": C, "clf__l1_ratio": [0.0], "clf__solver": ["lbfgs"]},   # ridge
        {"clf__C": C, "clf__l1_ratio": l1, "clf__solver": ["saga"]},       # elastic-net et lasso
    ]


def grille_bayes_naif(rapide: bool = False) -> dict:
    """Bayes naïf : lissage des variances (partie gaussienne) et lissage de Laplace (partie catégorielle)."""
    if rapide:
        return {"clf__estimator__var_smoothing": [1e-3], "clf__estimator__alpha": [1.0]}
    return {"clf__estimator__var_smoothing": [1e-9, 1e-3, 1e-2, 0.1, 0.3, 1.0],
            "clf__estimator__alpha": [0.01, 0.1, 1.0, 10.0]}


def grille_lda(rapide: bool = False, regularisation: bool = False) -> dict | list[dict]:
    """LDA : classique par défaut. Avec regularisation=True, essaie aussi de régulariser la
    covariance commune ("auto" : Ledoit-Wolf), avec le solveur lsqr."""
    classique = {"clf__shrinkage": [None], "clf__solver": ["svd"]}
    if rapide or not regularisation:
        return classique
    return [classique, {"clf__shrinkage": ["auto", 0.1, 0.5], "clf__solver": ["lsqr"]}]


def grille_knn(rapide: bool = False) -> dict:
    """k plus proches voisins : nombre de voisins k."""
    if rapide:
        return {"clf__n_neighbors": [401]}
    return {"clf__n_neighbors": [51, 101, 201, 301, 401, 601, 801, 1201]}


def grille_random_forest(rapide: bool = False) -> dict:
    """Forêt aléatoire, version rapide seulement (sinon : ``espace_random_forest``)."""
    return {"clf__min_samples_leaf": [200], "clf__max_features": [0.3]}


def grille_gradient_boosting(rapide: bool = False) -> dict:
    """Gradient boosting, version rapide seulement (sinon : ``espace_gradient_boosting``)."""
    return {"clf__max_leaf_nodes": [15], "clf__min_samples_leaf": [200],
            "clf__l2_regularization": [5.0], "clf__max_features": [0.5]}


# --------------------------------------------------------------------------
# Espaces de recherche de l'optimisation bayésienne
# --------------------------------------------------------------------------

def espace_random_forest(essai: optuna.Trial) -> dict:
    """Forêt aléatoire : taille minimale des feuilles, part des variables tirées à chaque
    coupure et part des séjours tirés pour chaque arbre. 300 arbres."""
    return {
        "clf__min_samples_leaf": essai.suggest_int("clf__min_samples_leaf", 5, 2000, log=True),
        "clf__max_features": essai.suggest_float("clf__max_features", 0.05, 1.0),
        "clf__max_samples": essai.suggest_float("clf__max_samples", 0.2, 1.0),
    }


def espace_gradient_boosting(essai: optuna.Trial) -> dict:
    """Gradient boosting : pas d'apprentissage, taille des arbres, taille des feuilles, pénalité L2
    et part des variables tirées à chaque coupure. Le nombre d'arbres est fixé par arrêt précoce."""
    return {
        "clf__learning_rate": essai.suggest_float("clf__learning_rate", 0.01, 0.3, log=True),
        "clf__max_leaf_nodes": essai.suggest_int("clf__max_leaf_nodes", 4, 128, log=True),
        "clf__min_samples_leaf": essai.suggest_int("clf__min_samples_leaf", 20, 3000, log=True),
        "clf__l2_regularization": essai.suggest_float("clf__l2_regularization", 1e-3, 100.0, log=True),
        "clf__max_features": essai.suggest_float("clf__max_features", 0.2, 1.0),
    }


# Modèles : fonction qui construit le pipeline, grille, espace bayésien (ou None)
MODELES = {
    "logistique": (logistique, grille_logistique, None),
    "random_forest": (random_forest, grille_random_forest, espace_random_forest),
    "gradient_boosting": (gradient_boosting, grille_gradient_boosting, espace_gradient_boosting),
    "bayes_naif": (bayes_naif, grille_bayes_naif, None),
    "lda": (lda, grille_lda, None),
    "knn": (knn, grille_knn, None),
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
# Recherche des réglages
# --------------------------------------------------------------------------

def _heure() -> str:
    return datetime.now().strftime("%H:%M:%S")


def _mesures(scores: dict, prefixe_test: str, prefixe_train: str) -> dict:
    """Mesures moyennes d'un réglage, avec le risque et le score de Brier remis en positif."""
    ligne = {"risque_cv": -scores[f"{prefixe_test}risque"], "risque_train": -scores[f"{prefixe_train}risque"]}
    for m in SCORING:
        ligne[m] = scores[f"{prefixe_test}{m}"]
        ligne[f"{m}_train"] = scores[f"{prefixe_train}{m}"]
    ligne["brier"], ligne["brier_train"] = -ligne["brier"], -ligne["brier_train"]
    return ligne


def _evaluer(construire, params, X, y, groups, cv, scoring, n_jobs) -> dict:
    """Mesures moyennes d'un réglage en validation croisée."""
    res = cross_validate(construire(X).set_params(**params), X, y, groups=groups, cv=cv,
                         scoring=scoring, return_train_score=True, n_jobs=n_jobs)
    scores = {k: v.mean() for k, v in res.items() if k.startswith(("test_", "train_"))}
    return _mesures(scores, "test_", "train_")


def recherche_grille(construire, grille, X, y, groups, cv, scoring, n_jobs, sauvegarde=None) -> pd.DataFrame:
    """Évalue tous les réglages d'une grille en validation croisée, un réglage après l'autre.

    Parameters
    ----------
    sauvegarde : Path ou None
        Fichier CSV où chaque réglage terminé est ajouté. S'il existe déjà, les réglages qu'il
        contient ne sont pas recalculés : le calcul reprend là où il s'était arrêté.

    Returns
    -------
    pd.DataFrame
        Une ligne par réglage : paramètres et mesures moyennes sur les plis.
    """
    reglages = list(ParameterGrid(grille))
    faits = {}
    if sauvegarde is not None and sauvegarde.exists():
        for _, l in pd.read_csv(sauvegarde).iterrows():
            faits[l["parametres"]] = l.to_dict()
        print(f"Reprise : {len(faits)} réglages sur {len(reglages)} déjà calculés", flush=True)

    lignes, debut = [], time.time()
    for i, params in enumerate(reglages, start=1):
        cle = repr(params)
        if cle in faits:
            lignes.append({**faits[cle], "parametres": params})
            continue
        t = time.time()
        ligne = {"parametres": params, **_evaluer(construire, params, X, y, groups, cv, scoring, n_jobs)}
        lignes.append(ligne)
        if sauvegarde is not None:
            pd.DataFrame([{**ligne, "parametres": cle}]).to_csv(
                sauvegarde, mode="a", header=not sauvegarde.exists(), index=False)
        meilleur = min(l["risque_cv"] for l in lignes)
        print(f"[{_heure()}] réglage {i}/{len(reglages)} : risque {ligne['risque_cv']:.4f} "
              f"({time.time() - t:.0f} s), meilleur {meilleur:.4f}, {(time.time() - debut) / 60:.0f} min écoulées",
              flush=True)
    return pd.DataFrame(lignes)


def recherche_bayesienne(construire, espace, X, y, groups, cv, scoring, n_essais, n_jobs,
                         sauvegarde=None, nom_etude="etude") -> pd.DataFrame:
    """Optimisation bayésienne des réglages (Optuna, TPE), avec la graine SEED.

    Chaque essai est évalué par la même validation croisée que les grilles, et Optuna
    cherche le plus petit risque moyen.

    Parameters
    ----------
    sauvegarde : Path ou None
        Base SQLite où Optuna enregistre chaque essai terminé. Si elle existe déjà, l'étude
        reprend avec les essais déjà faits, et seuls les essais manquants sont lancés.

    Returns
    -------
    pd.DataFrame
        Une ligne par essai terminé : paramètres et mesures moyennes sur les plis.
    """
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    stockage = None if sauvegarde is None else f"sqlite:///{sauvegarde.as_posix()}"
    etude = optuna.create_study(direction="minimize", storage=stockage, study_name=nom_etude,
                                load_if_exists=True)
    termines = lambda: [e for e in etude.trials if e.state == optuna.trial.TrialState.COMPLETE]
    # À la reprise, la graine est décalée du nombre d'essais déjà faits 
    etude.sampler = optuna.samplers.TPESampler(seed=SEED + len(termines()))
    if termines():
        print(f"Reprise : {len(termines())} essais sur {n_essais} déjà calculés", flush=True)
    debut = time.time()

    def objectif(essai):
        t = time.time()
        params = espace(essai)
        ligne = _evaluer(construire, params, X, y, groups, cv, scoring, n_jobs)
        essai.set_user_attr("mesures", ligne)
        meilleur = min([ligne["risque_cv"]] + [e.value for e in termines()])
        print(f"[{_heure()}] essai {len(termines()) + 1}/{n_essais} : risque {ligne['risque_cv']:.4f} "
              f"({time.time() - t:.0f} s), meilleur {meilleur:.4f}, {(time.time() - debut) / 60:.0f} min écoulées",
              flush=True)
        return ligne["risque_cv"]

    restants = n_essais - len(termines())
    if restants > 0:
        etude.optimize(objectif, n_trials=restants)
    return pd.DataFrame([{"essai": k, "parametres": e.params, **e.user_attrs["mesures"]}
                         for k, e in enumerate(termines(), start=1)])


# --------------------------------------------------------------------------
# Entraînement
# --------------------------------------------------------------------------

def _probas_hors_pli(modele, X, y, groups, cv) -> np.ndarray:
    """Probabilité de chaque séjour, prédite par un modèle qui n'a pas vu son patient."""
    proba = np.zeros(len(y))
    plis = list(cv.split(X, y, groups))
    for k, (tr, va) in enumerate(plis, start=1):
        m = clone(modele).fit(X.iloc[tr], y.iloc[tr])
        proba[va] = m.predict_proba(X.iloc[va])[:, 1]
        print(f"[{_heure()}] Probabilités hors-pli : pli {k}/{len(plis)}", flush=True)
    return proba


def fit_model(nom: str = "logistique",
              c: float = 10,
              grille: list[dict] | dict | None = None,
              rapide: bool = False,
              enregistrer: bool = True,
              n_jobs: int = 1,
              n_essais: int | None = None,
              recommencer: bool = False) -> dict:
    """Règle un modèle par validation croisée groupée et enregistre les résultats.

    Parameters
    ----------
    nom : str, default="logistique"
        Clé du dictionnaire ``MODELES``.
    c : float, default=10
        Coût d'un faux négatif. Un faux positif coûte 1.
    grille : dict, list of dict ou None, default=None
        Grille d'hyperparamètres. Si None : grille par défaut du modèle, ou optimisation
        bayésienne pour la forêt et le boosting.
    rapide : bool, default=False
        Utilise la grille réduite, sans optimisation bayésienne.
    enregistrer : bool, default=True
        Enregistre les tableaux et le modèle dans results/models/<nom>/, et sauvegarde
        l'avancement pendant la recherche.
    n_jobs : int, default=1
        Nombre de cœurs utilisés par la validation croisée.
    n_essais : int ou None, default=None
        Nombre d'essais de l'optimisation bayésienne. Si None : ``N_ESSAIS``.
    recommencer : bool, default=False
        Efface l'avancement sauvegardé et repart de zéro.

    Returns
    -------
    dict
        ``modele`` (réglage retenu, ajusté sur tout l'apprentissage), ``grille_cv`` (mesures de
        chaque réglage essayé), ``resultats`` (mesures du réglage retenu), ``risques`` (risque
        hors-pli selon c) et ``proba`` (probabilités hors-pli sur l'apprentissage).

    Notes
    -----
    Le réglage retenu est celui de plus petit risque moyen en validation croisée. Pendant la
    recherche, chaque réglage terminé est sauvegardé dans results/models/<nom>/ (avancement_*.csv
    pour une grille, optuna_*.db pour l'optimisation bayésienne). Si le calcul s'arrête, il suffit
    de le relancer : il reprend là où il s'était arrêté. La sauvegarde est effacée à la fin.
    """
    construire, grille_defaut, espace = MODELES[nom]
    suffixe = f"{nom}_c{c:g}"
    dossier = RESULTS_DIR / "models" / nom
    bayesienne = grille is None and espace is not None and not rapide
    sauvegarde = None
    if enregistrer:
        dossier.mkdir(parents=True, exist_ok=True)
        sauvegarde = dossier / (f"optuna_{suffixe}.db" if bayesienne else f"avancement_{suffixe}.csv")
        if recommencer and sauvegarde.exists():
            sauvegarde.unlink()

    X_train, y_train, groups_train = donnees_apprentissage()
    cv = cv_groupee()
    scoring = {"risque": scorer_cout(c), **SCORING}

    print(f"[{_heure()}] Réglage : {nom}, c = {c:g} (seuil de Bayes {seuil_bayes(c):.3f})", flush=True)
    if bayesienne:
        grille_cv = recherche_bayesienne(construire, espace, X_train, y_train, groups_train, cv, scoring,
                                         n_essais or N_ESSAIS[nom], n_jobs, sauvegarde, suffixe)
    else:
        grille_cv = recherche_grille(construire, grille if grille is not None else grille_defaut(rapide),
                                     X_train, y_train, groups_train, cv, scoring, n_jobs, sauvegarde)

    grille_cv = grille_cv.sort_values("risque_cv").reset_index(drop=True)
    grille_cv["retenu"] = grille_cv.index == 0
    meilleurs = grille_cv.loc[0, "parametres"]
    print(f"[{_heure()}] Réglage retenu : {meilleurs}, risque {grille_cv.loc[0, 'risque_cv']:.4f}", flush=True)

    print(f"[{_heure()}] Ajustement sur tout l'apprentissage ...", flush=True)
    modele = construire(X_train).set_params(**meilleurs).fit(X_train, y_train)
    resultats = pd.DataFrame([{"modele": nom, "c": c, "meilleurs_parametres": meilleurs,
                               **grille_cv.drop(columns=["essai", "parametres", "retenu"], errors="ignore").iloc[0].to_dict()}])

    proba = _probas_hors_pli(modele, X_train, y_train, groups_train, cv)
    risques = pd.DataFrame([{"modele": nom, "c": c_k, "seuil_bayes": seuil_bayes(c_k),
                             "risque_cv": risque(y_train, proba, c_k)}
                            for c_k in RAPPORTS_COUT])

    if enregistrer:
        grille_cv.to_csv(dossier / f"grille_{suffixe}.csv", index=False)
        resultats.to_csv(dossier / f"cv_{suffixe}.csv", index=False)
        risques.to_csv(dossier / f"risques_{suffixe}.csv", index=False)
        joblib.dump(modele, dossier / f"{suffixe}.joblib")
        if sauvegarde is not None and sauvegarde.exists():
            sauvegarde.unlink()
        print(f"[{_heure()}] Résultats enregistrés dans {dossier}", flush=True)

    return {"modele": modele, "grille_cv": grille_cv, "resultats": resultats, "risques": risques, "proba": proba}


def fit_modele_final(c: float = 10) -> dict:
    """Ajuste et enregistre le modèle final : la meilleure logistique qui sélectionne des variables.

    La grille de la logistique doit avoir été calculée par ``fit_model("logistique")``. Parmi ses
    réglages avec une part de lasso (l1_ratio > 0), on prend celui de plus petit risque moyen.
    Le ridge est écarté parce qu'il garde toutes les colonnes.

    Returns
    -------
    dict
        ``modele`` (ajusté sur tout l'apprentissage) et ``resultats`` (mesures en validation croisée).
    """
    grille = pd.read_csv(RESULTS_DIR / "models" / "logistique" / f"grille_logistique_c{c:g}.csv")
    grille["parametres"] = grille["parametres"].apply(ast.literal_eval)
    parcimonieux = grille[grille["parametres"].apply(lambda p: p["clf__l1_ratio"] > 0)]
    ligne = parcimonieux.loc[parcimonieux["risque_cv"].idxmin()]

    X_train, y_train, _ = donnees_apprentissage()
    modele = logistique(X_train).set_params(**ligne["parametres"]).fit(X_train, y_train)
    n_colonnes = int((modele["clf"].coef_ != 0).sum())
    print(f"Modèle final : {ligne['parametres']}, risque {ligne['risque_cv']:.4f}, {n_colonnes} colonnes gardées")

    resultats = pd.DataFrame([{"modele": "modele_final", "c": c, "meilleurs_parametres": ligne["parametres"],
                               "colonnes_gardees": n_colonnes,
                               **ligne.drop(["parametres", "retenu"]).to_dict()}])
    dossier = RESULTS_DIR / "models" / "modele_final"
    dossier.mkdir(parents=True, exist_ok=True)
    resultats.to_csv(dossier / f"cv_modele_final_c{c:g}.csv", index=False)
    joblib.dump(modele, dossier / f"modele_final_c{c:g}.joblib")
    print(f"Modèle final enregistré dans {dossier}")
    return {"modele": modele, "resultats": resultats}
