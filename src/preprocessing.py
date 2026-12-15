"""
Prétraitement des données et construction du pipeline ML.
"""

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# Colonnes numériques
NUM_COLS = ["age", "tenure", "monthly_charges"]

# Colonnes catégorielles
CAT_COLS = ["gender"]

# Variables explicatives
FEATURES = NUM_COLS + CAT_COLS

# Variable cible
TARGET = "churn"


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Nettoie les valeurs manquantes du DataFrame."""

    df = df.copy()

    for col in df.columns:
        if col == TARGET:
            continue

        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna("Other")

    return df


def build_model(**params) -> Pipeline:
    """
    Construit un pipeline complet :
    prétraitement + Random Forest.
    """

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                SimpleImputer(strategy="median"),
                NUM_COLS
            ),
            (
                "cat",
                Pipeline([
                    ("impute", SimpleImputer(strategy="most_frequent")),
                    (
                        "onehot",
                        OneHotEncoder(handle_unknown="ignore")
                    )
                ]),
                CAT_COLS
            )
        ]
    )

    clf = RandomForestClassifier(
        random_state=42,
        n_jobs=-1,
        **params
    )

    return Pipeline([
        ("prep", preprocessor),
        ("clf", clf)
    ])
