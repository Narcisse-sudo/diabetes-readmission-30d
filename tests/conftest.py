"""Données partagées par les tests.

Les tests qui utilisent les vraies données sont sautés si data/raw ne contient pas
les fichiers vérifiés (cas du dépôt GitHub, où les données ne sont pas versionnées).
Lancer d'abord : uv run python scripts/download_data.py
"""

import pytest

from readmission.data import load, verify
from readmission.preprocessing import preprocess


@pytest.fixture(scope="session")
def brut():
    if not verify():
        pytest.skip("données absentes de data/raw")
    return load()


@pytest.fixture(scope="session")
def pretraite(brut):
    return preprocess(brut)
