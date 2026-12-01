import os

DATA_API_URL = os.getenv("DATA_API_URL", "http://localhost:8001")
ML_API_URL = os.getenv("ML_API_URL", "http://localhost:8002")

RISK_COLORS = {
    "Normal": "#2ecc71",
    "Suspicious": "#f39c12",
    "High Risk": "#e67e22",
    "Fraudulent": "#e74c3c",
}

RISK_LABELS = {0: "Normal", 1: "Suspicious", 2: "High Risk", 3: "Fraudulent"}
TRANSACTION_TYPES = ["UPI", "Debit Card", "Credit Card", "Mobile Banking", "Internet Banking"]
