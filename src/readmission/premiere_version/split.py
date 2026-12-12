"""Découpage par patient : apprentissage et test, sans patient commun entre les ensembles.

- Le test (20 %) est mis de côté une fois pour toutes et n'est utilisé qu'à la fin.
- Les réglages se font par validation croisée sur l'apprentissage (cv_folds).
- Les deux découpages sont groupés par patient (un patient n'est jamais des deux
  côtés) et stratifiés (même part de réhospitalisations < 30 j partout).
"""

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42
N_FOLDS_TEST = 5   # 1 pli sur 5 -> 20 % de test
N_FOLDS_CV = 5


def train_test_split_patients(
    X: pd.DataFrame, y: pd.Series, groups: pd.Series, seed: int = SEED
):
    """Renvoie X_train, X_test, y_train, y_test, groups_train, groups_test.

    Le découpage est déterministe : même graine -> mêmes patients en test.
    """
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS_TEST, shuffle=True, random_state=seed)
    idx_train, idx_test = next(sgkf.split(X, y, groups))

    assert not set(groups.iloc[idx_train]) & set(groups.iloc[idx_test]), "patient commun"
    return (
        X.iloc[idx_train], X.iloc[idx_test],
        y.iloc[idx_train], y.iloc[idx_test],
        groups.iloc[idx_train], groups.iloc[idx_test],
    )


def cv_folds(n_splits: int = N_FOLDS_CV, seed: int = SEED) -> StratifiedGroupKFold:
    """Validation croisée à utiliser sur l'apprentissage (passer groups=groups_train)."""
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
