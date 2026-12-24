import sys

import pandas as pd
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report

FEATURES = ["age", "gender", "tenure", "monthly_charges"]


def simulate_production(reference: pd.DataFrame) -> pd.DataFrame:
    """Simule un lot de production : clientèle plus âgée et tarifs en hausse de 15 %."""
    current = reference.sample(frac=0.3, random_state=1).copy()
    current["age"] = (current["age"] + 15).clip(upper=100)
    current["monthly_charges"] = current["monthly_charges"] * 1.15
    return current


if __name__ == "__main__":
    reference = pd.read_csv("data/raw.csv")[FEATURES]
    current = simulate_production(reference)

    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference, current_data=current)
    report.save_html("metrics/drift_report.html")

    result = report.as_dict()["metrics"][0]["result"]

    n_drifted = result["number_of_drifted_columns"]
    n_total = result["number_of_columns"]

    print(f"Colonnes avec drift : {n_drifted}/{n_total}")

    if result["dataset_drift"]:
        print("ALERTE : dérive des données détectée.")
        sys.exit(1)

    print("OK : aucune dérive globale détectée.")
