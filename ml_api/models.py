from pydantic import BaseModel, Field
from typing import Optional


RISK_LABELS = {
    0: "Normal",
    1: "Suspicious",
    2: "High Risk",
    3: "Fraudulent",
}

TRANSACTION_TYPES = ["UPI", "Debit Card", "Credit Card", "Mobile Banking", "Internet Banking"]


class PredictionInput(BaseModel):
    transaction_amount: float = Field(..., gt=0)
    transaction_type: str
    account_age_days: int = Field(..., ge=0)
    transaction_hour: int = Field(..., ge=0, le=23)
    international_transaction: bool
    failed_attempts: int = Field(..., ge=0)
    device_trust_score: float = Field(..., ge=0.0, le=1.0)
    transactions_last_24h: int = Field(..., ge=0)
    location_mismatch: bool
    previous_fraud_count: int = Field(..., ge=0)
    transaction_velocity: float = Field(..., ge=0.0)


class PredictionResponse(BaseModel):
    transaction_id: str
    predicted_class: int
    risk_category: str
    confidence_score: float
    probability_scores: dict
    model_version: str
