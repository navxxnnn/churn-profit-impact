from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.features import prepare

app = FastAPI(
    title="Churn Profit Impact API",
    description="Customer churn risk scoring and retention-profit simulation.",
    version="0.1.0",
)

MODEL_PATH = Path("models/churn_model.joblib")
_model = None


def get_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail="Model not trained. Run `python -m src.train` first.",
            )
        _model = joblib.load(MODEL_PATH)
    return _model


class CustomerFeatures(BaseModel):
    gender: str = Field(default="Male", example="Male")
    SeniorCitizen: int = Field(default=0, example=0)
    Partner: str = Field(default="No", example="No")
    Dependents: str = Field(default="No", example="No")
    tenure: int = Field(default=12, ge=0, le=72, example=12)
    PhoneService: str = Field(default="Yes", example="Yes")
    MultipleLines: str = Field(default="No", example="No")
    InternetService: str = Field(default="DSL", example="DSL")
    OnlineSecurity: str = Field(default="No", example="No")
    OnlineBackup: str = Field(default="No", example="No")
    DeviceProtection: str = Field(default="No", example="No")
    TechSupport: str = Field(default="No", example="No")
    StreamingTV: str = Field(default="No", example="No")
    StreamingMovies: str = Field(default="No", example="No")
    Contract: str = Field(default="Month-to-month", example="Month-to-month")
    PaperlessBilling: str = Field(default="Yes", example="Yes")
    PaymentMethod: str = Field(
        default="Electronic check", example="Electronic check"
    )
    MonthlyCharges: float = Field(default=70.0, ge=0, example=70.0)
    TotalCharges: float = Field(default=840.0, ge=0, example=840.0)


class PredictionResponse(BaseModel):
    churn_probability: float
    risk_band: str
    recommendation: str


@app.get("/")
def root():
    return {
        "service": "churn-profit-impact",
        "version": "0.1.0",
        "docs": "/docs",
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerFeatures):
    """Score a single customer's churn probability."""
    df = pd.DataFrame([customer.model_dump()])
    prepared = prepare(df)
    model = get_model()
    proba = float(model.predict_proba(prepared)[0, 1])

    if proba >= 0.70:
        band = "high"
        rec = "Prioritize for immediate retention outreach."
    elif proba >= 0.40:
        band = "moderate"
        rec = "Consider a targeted retention offer."
    else:
        band = "low"
        rec = "Continue standard engagement."

    return PredictionResponse(
        churn_probability=proba,
        risk_band=band,
        recommendation=rec,
    )


@app.post("/predict-batch")
def predict_batch(customers: list[CustomerFeatures]):
    """Score multiple customers at once."""
    if not customers:
        raise HTTPException(status_code=400, detail="Empty customer list")
    df = pd.DataFrame([c.model_dump() for c in customers])
    prepared = prepare(df)
    model = get_model()
    probas = model.predict_proba(prepared)[:, 1]
    return [
        {"churn_probability": float(p)} for p in probas
    ]
