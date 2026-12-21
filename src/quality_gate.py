"""Quality gate : vérifie la qualité du modèle avant promotion."""

import json
import sys

import yaml
from mlflow import MlflowClient


with open("params.yaml", encoding="utf-8") as f:
    min_auc = yaml.safe_load(f)["gate"]["min_auc"]

with open("metrics/metrics.json", encoding="utf-8") as f:
    metrics = json.load(f)


if metrics["test_auc"] < min_auc:
    print(
        f"ÉCHEC : AUC {metrics['test_auc']} < {min_auc}. "
        f"Version {metrics['model_version']} non promue."
    )
    sys.exit(1)


MlflowClient().set_registered_model_alias(
    "churn_model",
    "production",
    str(metrics["model_version"])
)

print(
    f"OK : AUC {metrics['test_auc']} >= {min_auc}. "
    f"churn_model v{metrics['model_version']} -> @production"
)
