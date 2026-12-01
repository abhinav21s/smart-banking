"""
Bootstrap script — runs inside Docker after the Data API is healthy.
1. Checks if data already exists (skips generation on restarts).
2. Generates synthetic transactions via the Data API bulk endpoint.
3. Runs the ML training pipeline (skips if model file already exists).
4. If model exists but metrics are missing from MongoDB, re-evaluates and saves metrics.

Exits with code 0 on success, non-zero on failure.
"""
import os
import sys
import time
import requests
from pymongo import MongoClient

DATA_API_URL = os.environ.get("DATA_API_URL", "http://data_api:8001")
MONGO_URI = os.environ.get("MONGO_URI", "mongodb://mongo:27017")
MONGO_DB = os.environ.get("MONGO_DB", "banking_db")
TRANSACTION_COUNT = int(os.environ.get("TRANSACTION_COUNT", "15000"))
MIN_TRANSACTIONS_TO_SKIP = 5000


def wait_for_data_api(max_retries: int = 30, delay: int = 5):
    print(f"Waiting for Data API at {DATA_API_URL} ...")
    for i in range(max_retries):
        try:
            r = requests.get(f"{DATA_API_URL}/health", timeout=5)
            if r.status_code == 200:
                print("Data API is ready.")
                return
        except Exception:
            pass
        print(f"  Not ready yet, retrying in {delay}s... ({i+1}/{max_retries})")
        time.sleep(delay)
    print("ERROR: Data API did not become ready in time.")
    sys.exit(1)


def count_existing_transactions() -> int:
    try:
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
        db = client[MONGO_DB]
        count = db.transactions.count_documents({})
        client.close()
        return count
    except Exception as e:
        print(f"Warning: could not count transactions: {e}")
        return 0


def metrics_exist_in_mongo() -> bool:
    try:
        client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
        db = client[MONGO_DB]
        doc = db.model_metrics.find_one({"latest": True})
        client.close()
        return doc is not None
    except Exception:
        return False


def generate_transactions():
    existing = count_existing_transactions()
    if existing >= MIN_TRANSACTIONS_TO_SKIP:
        print(f"Found {existing} existing transactions — skipping generation.")
        return
    print(f"Generating {TRANSACTION_COUNT} transactions via Data API...")
    r = requests.post(
        f"{DATA_API_URL}/api/transactions/generate/bulk?count={TRANSACTION_COUNT}",
        timeout=300,
    )
    r.raise_for_status()
    data = r.json()
    print(f"  {data.get('message', 'Done.')}")


def run_training():
    model_path = os.environ.get("MODEL_PATH", "/app/models/best_model.pkl")
    model_exists = os.path.exists(model_path)
    metrics_exist = metrics_exist_in_mongo()

    if model_exists and metrics_exist:
        print(f"Model and metrics already exist — skipping training.")
        return

    if model_exists and not metrics_exist:
        # Model file is there but metrics weren't saved (previous crash).
        # Re-run only the evaluation + metric saving part.
        print("Model exists but metrics missing in MongoDB — re-evaluating and saving metrics...")
        _re_evaluate_and_save_metrics(model_path)
        return

    print("Starting full ML training pipeline...")
    sys.path.insert(0, "/app")
    os.environ["GIT_PYTHON_REFRESH"] = "quiet"
    from ml_pipeline.train import run_training as train
    train()


def _re_evaluate_and_save_metrics(model_path: str):
    """
    Load the saved model + pipeline, re-run predictions on a test split,
    compute all metrics, and save them to MongoDB.
    """
    import joblib
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        confusion_matrix, classification_report, roc_auc_score
    )
    from pymongo import MongoClient
    from datetime import datetime, timezone
    import numpy as np

    sys.path.insert(0, "/app")
    os.environ["GIT_PYTHON_REFRESH"] = "quiet"

    pipeline_path = os.environ.get("PIPELINE_PATH", "/app/models/preprocessing_pipeline.pkl")

    print("  Loading model and pipeline...")
    model = joblib.load(model_path)
    pipeline = joblib.load(pipeline_path)

    print("  Loading transactions from MongoDB...")
    client = MongoClient(MONGO_URI)
    db = client[MONGO_DB]

    from ml_pipeline.config import FEATURE_COLUMNS, TARGET_COLUMN
    from ml_pipeline.preprocessing import prepare_features

    projection = {col: 1 for col in FEATURE_COLUMNS + [TARGET_COLUMN]}
    projection["_id"] = 0
    records = list(db.transactions.find({}, projection))
    df = pd.DataFrame(records)

    X, y = prepare_features(df)
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    X_test_proc = pipeline.transform(X_test)

    y_pred = model.predict(X_test_proc)
    y_proba = model.predict_proba(X_test_proc)

    model_name = type(model).__name__

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    rec = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    cm = confusion_matrix(y_test, y_pred).tolist()
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

    try:
        roc_auc = float(roc_auc_score(y_test, y_proba, multi_class="ovr", average="macro"))
    except Exception:
        roc_auc = None

    per_class_f1 = {}
    for cls in range(4):
        per_class_f1[str(cls)] = round(float(report.get(str(cls), {}).get("f1-score", 0.0)), 4)

    metrics = {
        model_name: {
            "model_name": model_name,
            "accuracy": round(acc, 4),
            "macro_precision": round(prec, 4),
            "macro_recall": round(rec, 4),
            "macro_f1": round(f1, 4),
            "roc_auc": round(roc_auc, 4) if roc_auc else None,
            "confusion_matrix": cm,
            "classification_report": report,
            "per_class_f1": per_class_f1,
        }
    }

    db.model_metrics.update_many({"latest": True}, {"$set": {"latest": False}})
    db.model_metrics.insert_one({
        "latest": True,
        "best_model": model_name,
        "all_models": metrics,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    })
    client.close()
    print(f"  Metrics saved to MongoDB. Best model: {model_name}, Macro F1: {f1:.4f}")


if __name__ == "__main__":
    print("=" * 60)
    print("Bootstrapper starting")
    print("=" * 60)

    os.environ["GIT_PYTHON_REFRESH"] = "quiet"
    wait_for_data_api()
    generate_transactions()
    run_training()

    print("=" * 60)
    print("Bootstrap complete. ml_api and dashboard can now start.")
    print("=" * 60)
    sys.exit(0)
