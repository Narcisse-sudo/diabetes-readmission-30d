"""Découpage des données par patient."""

from sklearn.model_selection import GroupKFold, GroupShuffleSplit

SEED = 42
TEST_SIZE = 0.2


def split_train_test(X, y, groups):
    """Découpe les données en apprentissage et test, sans patient commun.

    Parameters
    ----------
    X : pd.DataFrame
        Variables explicatives.
    y : pd.Series
        Cible.
    groups : pd.Series
        Identifiant du patient de chaque séjour.

    Returns
    -------
    tuple
        X_train, X_test, y_train, y_test, groups_train, groups_test.
        Le test contient 20 % des patients.
    """
    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
    idx_train, idx_test = next(gss.split(X, y, groups))
    return (
        X.iloc[idx_train], X.iloc[idx_test],
        y.iloc[idx_train], y.iloc[idx_test],
        groups.iloc[idx_train], groups.iloc[idx_test],
    )


def cv_groupee(n_splits=5):
    """Validation croisée groupée par patient.

    Parameters
    ----------
    n_splits : int, default=5
        Nombre de plis.

    Returns
    -------
    GroupKFold
        Chaque patient est dans un seul pli de validation.
    """
    return GroupKFold(n_splits=n_splits)

