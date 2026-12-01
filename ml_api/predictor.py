"""
Loads the trained model + preprocessing pipeline once at startup and
exposes a predict() function. Never retrains on request.
"""
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from .config import settings

_model = None
_pipeline = None
_model_version = "unknown"

FEATURE_COLUMNS = [
    "transaction_amount",
    "transaction_type",
    "account_age_days",
    "transaction_hour",
    "international_transaction",
    "failed_attempts",
    "device_trust_score",
    "transactions_last_24h",
    "location_mismatch",
    "previous_fraud_count",
    "transaction_velocity",
]


def load_artifacts():
    global _model, _pipeline, _model_version
    model_path = Path(settings.model_path)
    pipeline_path = Path(settings.pipeline_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found at {model_path}. Run the ML training pipeline first."
        )
    if not pipeline_path.exists():
        raise FileNotFoundError(
            f"Pipeline file not found at {pipeline_path}. Run the ML training pipeline first."
        )

    _model = joblib.load(model_path)
    _pipeline = joblib.load(pipeline_path)

    # Read version tag if present
    version_path = model_path.parent / "model_version.txt"
    if version_path.exists():
        _model_version = version_path.read_text().strip()
    else:
        _model_version = "1.0.0"


def predict(input_data: dict) -> dict:
    if _model is None or _pipeline is None:
        raise RuntimeError("Model artifacts not loaded. Call load_artifacts() first.")

    df = pd.DataFrame([input_data])[FEATURE_COLUMNS]
    # Boolean → int
    df["international_transaction"] = df["international_transaction"].astype(int)
    df["location_mismatch"] = df["location_mismatch"].astype(int)

    X = _pipeline.transform(df)
    pred_class = int(_model.predict(X)[0])
    proba = _model.predict_proba(X)[0]

    probability_scores = {
        "Normal": round(float(proba[0]), 4),
        "Suspicious": round(float(proba[1]), 4),
        "High Risk": round(float(proba[2]), 4),
        "Fraudulent": round(float(proba[3]), 4),
    }
    confidence = round(float(np.max(proba)), 4)

    return {
        "predicted_class": pred_class,
        "confidence_score": confidence,
        "probability_scores": probability_scores,
        "model_version": _model_version,
    }


def get_model_version() -> str:
    return _model_version
