# tests/conftest.py
# Nom spécial : pytest lit ce fichier tout seul et partage
# ses fixtures avec tous les tests du dossier, sans import.

import pytest  # outil de test, fournit @pytest.fixture

from src.make_dataset import make_dataset
from src.preprocessing import (
    FEATURES,
    TARGET,
    build_model,
)


@pytest.fixture(scope="session")
def small_model():
    """Petit modèle entraîné rapidement pour les tests."""

    # Crée 300 clients fictifs en mémoire.
    df = make_dataset(n=300, seed=0)

    # Sépare les entrées (X) et la réponse à apprendre (y).
    X = df[FEATURES]
    y = df[TARGET]

    # Construit un petit modèle pour aller vite.
    model = build_model(n_estimators=10, max_depth=3)

    # Entraîne le pipeline.
    model.fit(X, y)

    # Retourne le modèle entraîné.
    return model
