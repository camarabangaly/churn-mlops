"""
Génération d'un jeu de données synthétique de churn.
La génération est reproductible grâce à une graine fixe.
"""

import numpy as np
import pandas as pd


def make_dataset(n: int = 3000, seed: int = 42) -> pd.DataFrame:
    """Génère un dataset synthétique de prédiction du churn."""

    rng = np.random.default_rng(seed)

    # Caractéristiques des clients
    age = rng.integers(18, 81, n)

    gender = rng.choice(
        ["M", "F", "Other"],
        size=n,
        p=[0.48, 0.48, 0.04]
    )

    tenure = rng.integers(0, 73, n)

    monthly_charges = np.round(
        rng.uniform(30, 120, n), 2
    )

    # Le churn augmente avec le prix,
    # la faible ancienneté et l'âge.
    logit = (
        -1.0
        + 0.035 * (monthly_charges - 70)
        - 0.06 * (tenure - 36)
        - 0.02 * (age - 45)
    )

    # Calcul de la probabilité de churn
    churn = (
        rng.random(n) < 1 / (1 + np.exp(-logit))
    ).astype(int)

    # Création du DataFrame
    return pd.DataFrame({
        "age": age,
        "gender": gender,
        "tenure": tenure,
        "monthly_charges": monthly_charges,
        "churn": churn
    })


if __name__ == "__main__":

    df = make_dataset()

    # Enregistrement du dataset
    df.to_csv("data/raw.csv", index=False)

    # Affichage des informations
    print(
        f"data/raw.csv : {len(df)} lignes, "
        f"taux de churn = {df['churn'].mean():.2%}"
    )
