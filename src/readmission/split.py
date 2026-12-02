"""Découpage par patient : apprentissage et test."""

from sklearn.model_selection import GroupKFold, GroupShuffleSplit

SEED = 42
TEST_SIZE = 0.2


def split_train_test(X, y, groups):
    """Découpe en apprentissage (80 % des patients) et test (20 %), sans patient commun."""
    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
    idx_train, idx_test = next(gss.split(X, y, groups))
    return (
        X.iloc[idx_train], X.iloc[idx_test],
        y.iloc[idx_train], y.iloc[idx_test],
        groups.iloc[idx_train], groups.iloc[idx_test],
    )


def cv_groupee(n_splits=5):
    """Validation croisée par patient : chaque patient est dans un seul pli de validation."""
    return GroupKFold(n_splits=n_splits)

