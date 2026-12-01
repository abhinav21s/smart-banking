from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    mongo_uri: str = "mongodb://localhost:27017"
    mongo_db: str = "banking_db"
    model_path: str = "models/best_model.pkl"
    pipeline_path: str = "models/preprocessing_pipeline.pkl"
    mlflow_tracking_uri: str = "http://localhost:5000"

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()

MODELS_DIR = Path("models")
MODELS_DIR.mkdir(exist_ok=True)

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

TARGET_COLUMN = "risk_category"

CATEGORICAL_FEATURES = ["transaction_type"]
NUMERICAL_FEATURES = [
    "transaction_amount",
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
