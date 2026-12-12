"""Protocole : découpage par patient, reproductibilité et pré-traitements appris dans chaque pli."""

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from readmission.split import cv_groupee, split_train_test
from readmission.training import MODELES


def donnees_jouet(n_patients=300, seed=0):
    """Petites données où chaque patient a de 1 à 4 séjours."""
    rng = np.random.default_rng(seed)
    groups = pd.Series(np.repeat(np.arange(n_patients), rng.integers(1, 5, n_patients)))
    X = pd.DataFrame({"x": rng.normal(size=len(groups))})
    y = pd.Series(rng.integers(0, 2, len(groups)))
    return X, y, groups


def test_aucun_patient_en_apprentissage_et_en_test():
    X, y, groups = donnees_jouet()
    _, _, _, _, groups_train, groups_test = split_train_test(X, y, groups)
    assert set(groups_train).isdisjoint(groups_test)
    assert len(groups_train) + len(groups_test) == len(groups)


def test_decoupage_reproductible():
    X, y, groups = donnees_jouet()
    premier = split_train_test(X, y, groups)[5]
    second = split_train_test(X, y, groups)[5]
    assert premier.index.equals(second.index)


def test_aucun_patient_dans_deux_plis():
    X, y, groups = donnees_jouet()
    for idx_train, idx_val in cv_groupee().split(X, y, groups):
        assert set(groups.iloc[idx_train]).isdisjoint(groups.iloc[idx_val])


def test_effectifs_apprentissage_et_test(pretraite):
    X, y, groups = pretraite
    _, _, y_train, y_test, groups_train, groups_test = split_train_test(X, y, groups)
    assert (len(y_train), len(y_test)) == (79_567, 19_773)
    assert (groups_train.nunique(), groups_test.nunique()) == (55_989, 13_998)
    assert set(groups_train).isdisjoint(groups_test)


def test_encodage_dans_le_pipeline_de_chaque_modele(pretraite):
    X, _, _ = pretraite
    for nom, (construire, _, _) in MODELES.items():
        modele = construire(X)
        assert isinstance(modele, Pipeline), nom
        assert modele.steps[0][0] == "prep", nom
