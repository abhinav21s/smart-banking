from pydantic import BaseModel, Field
from typing import Optional
from enum import IntEnum


class RiskCategory(IntEnum):
    NORMAL = 0
    SUSPICIOUS = 1
    HIGH_RISK = 2
    FRAUDULENT = 3


RISK_LABELS = {
    0: "Normal",
    1: "Suspicious",
    2: "High Risk",
    3: "Fraudulent",
}

TRANSACTION_TYPES = ["UPI", "Debit Card", "Credit Card", "Mobile Banking", "Internet Banking"]


class TransactionInput(BaseModel):
    customer_id: Optional[str] = None
    transaction_amount: float = Field(..., gt=0)
    transaction_type: str = Field(..., description="UPI, Debit Card, Credit Card, Mobile Banking, Internet Banking")
    account_age_days: int = Field(..., ge=0)
    transaction_hour: int = Field(..., ge=0, le=23)
    international_transaction: bool
    failed_attempts: int = Field(..., ge=0)
    device_trust_score: float = Field(..., ge=0.0, le=1.0)
    transactions_last_24h: int = Field(..., ge=0)
    location_mismatch: bool
    previous_fraud_count: int = Field(..., ge=0)
    transaction_velocity: float = Field(..., ge=0.0)


class TransactionRecord(TransactionInput):
    transaction_id: str
    risk_category: int
    risk_label: str
    created_at: str
