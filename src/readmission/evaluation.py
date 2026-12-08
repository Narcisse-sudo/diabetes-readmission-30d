"""Évaluation : accuracy, rappel, précision, F1, aire sous la courbe précision-rappel, AUC ROC, matrices de confusion."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def scores(y_true, y_pred, y_score=None) -> dict:
    """Métriques pour la classe positive (réhospitalisation < 30 j).

    y_pred  : prédictions 0/1
    y_score : score ou probabilité de la classe 1 (facultatif) -> AUC-PR et AUC ROC
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    res = {
        "accuracy": accuracy_score(y_true, y_pred),
        "rappel": recall_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "part_predite_positive": (tp + fp) / len(y_true),
        "VP": tp, "FP": fp, "FN": fn, "VN": tn,
    }
    if y_score is not None and len(np.unique(y_score)) > 1:
        res["AUC_PR"] = average_precision_score(y_true, y_score)
        res["AUC_ROC"] = roc_auc_score(y_true, y_score)
    else:
        # Score constant : AUC-PR = taux de positifs, AUC ROC = 0,5
        res["AUC_PR"] = float(np.mean(y_true))
        res["AUC_ROC"] = 0.5
    return res


def tableau(resultats: dict[str, dict]) -> pd.DataFrame:
    """Met les scores de plusieurs modèles dans un tableau (une ligne par modèle)."""
    cols = ["accuracy", "rappel", "precision", "F1", "AUC_PR", "AUC_ROC", "part_predite_positive",
            "VP", "FP", "FN", "VN"]
    return pd.DataFrame(resultats).T[cols]
