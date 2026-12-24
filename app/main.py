import os
import time
from typing import Literal

import mlflow.sklearn
import pandas as pd
from fastapi import Depends, FastAPI
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

MODEL_URI = os.getenv("MODEL_URI", "models:/churn_model@production")

app = FastAPI(title="Churn API")

PREDICTIONS = Counter(
    "predictions_total",
    "Nombre total de prédictions",
    ["result"]
)

LATENCY = Histogram(
    "prediction_latency_seconds",
    "Latence des prédictions"
)

_model = None


def get_model():
    """Charge le modèle au premier appel."""
    global _model

    if _model is None:
        _model = mlflow.sklearn.load_model(MODEL_URI)

    return _model


class Customer(BaseModel):
    age: int = Field(ge=18, le=100)
    gender: Literal["M", "F", "Other"]
    tenure: int = Field(ge=0, le=72)
    monthly_charges: float = Field(gt=0)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(customer: Customer, model=Depends(get_model)):
    start = time.perf_counter()

    X = pd.DataFrame([customer.model_dump()])

    proba = float(model.predict_proba(X)[0, 1])
    pred = int(proba >= 0.5)

    PREDICTIONS.labels(result=str(pred)).inc()
    LATENCY.observe(time.perf_counter() - start)

    return {
        "churn_prediction": pred,
        "churn_probability": round(proba, 4)
    }


@app.get("/metrics")
def metrics():
    return Response(
        generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )
