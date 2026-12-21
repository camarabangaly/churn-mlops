import json
import os
import subprocess

import mlflow
import mlflow.sklearn
import optuna
import pandas as pd
import yaml

from mlflow import MlflowClient
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score, train_test_split

from src.preprocessing import FEATURES, TARGET, build_model, clean_data


# Chargement des paramètres
with open("params.yaml", encoding="utf-8") as f:
    PARAMS = yaml.safe_load(f)["train"]


def git_commit() -> str:
    """Récupère le dernier commit Git."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"]
        ).decode().strip()
    except Exception:
        return "unknown"


def data_md5() -> str:
    """Récupère le hash DVC du dataset."""
    try:
        with open("data/raw.csv.dvc", encoding="utf-8") as f:
            meta = yaml.safe_load(f)
        return meta["outs"][0]["md5"]
    except Exception:
        return "unknown"


def latest_version(run_id: str) -> int:
    """Récupère la version du modèle créée par le run."""
    versions = MlflowClient().search_model_versions(
        f"run_id='{run_id}'"
    )
    return int(versions[0].version)


def main():

    # 1. Charger et nettoyer les données
    df = clean_data(pd.read_csv("data/raw.csv"))

    X = df[FEATURES]
    y = df[TARGET]

    # 2. Séparer les données : 80 % entraînement, 20 % test
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=PARAMS["test_size"],
        random_state=PARAMS["seed"],
        stratify=y
    )

    # 3. Fonction d'optimisation Optuna
    def objective(trial):

        params = {
            "n_estimators": trial.suggest_int(
                "n_estimators", 50, 200
            ),
            "max_depth": trial.suggest_int(
                "max_depth", 3, 15
            ),
            "min_samples_leaf": trial.suggest_int(
                "min_samples_leaf", 1, 20
            ),
        }

        with mlflow.start_run(
            nested=True,
            run_name=f"trial-{trial.number}"
        ):
            auc = cross_val_score(
                build_model(**params),
                X_train,
                y_train,
                cv=3,
                scoring="roc_auc"
            ).mean()

            mlflow.log_params(params)
            mlflow.log_metric("cv_auc", auc)

        return auc

    # 4. Création de l'expérience MLflow
    mlflow.set_experiment("churn-optuna")

    # 5. Run parent
    with mlflow.start_run(run_name="optuna-search") as run:

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(
                seed=PARAMS["seed"]
            )
        )

        # 6. Lancer les essais Optuna
        study.optimize(
            objective,
            n_trials=PARAMS["n_trials"]
        )

        # 7. Entraîner le modèle avec les meilleurs paramètres
        model = build_model(
            **study.best_params
        ).fit(X_train, y_train)

        # 8. Évaluer le modèle sur le jeu de test
        test_auc = roc_auc_score(
            y_test,
            model.predict_proba(X_test)[:, 1]
        )

        # 9. Enregistrer les paramètres et métriques
        mlflow.log_params(study.best_params)

        mlflow.log_metrics({
            "best_cv_auc": study.best_value,
            "test_auc": test_auc
        })

        # 10. Associer le modèle au code et aux données
        mlflow.set_tags({
            "git_commit": git_commit(),
            "data_md5": data_md5()
        })

        # 11. Enregistrer le modèle dans le Model Registry
        mlflow.sklearn.log_model(
            model,
            "model",
            registered_model_name="churn_model",
            input_example=X_test.head(3)
        )

        # 12. Générer le fichier de métriques
        metrics = {
            "test_auc": round(test_auc, 4),
            "best_cv_auc": round(study.best_value, 4),
            "run_id": run.info.run_id,
            "model_version": latest_version(run.info.run_id)
        }

        os.makedirs("metrics", exist_ok=True)

        with open(
            "metrics/metrics.json",
            "w",
            encoding="utf-8"
        ) as f:
            json.dump(metrics, f, indent=2)

        print(
            f"AUC test = {test_auc:.4f} | "
            f"version enregistrée = {metrics['model_version']}"
        )


if __name__ == "__main__":
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    main()
