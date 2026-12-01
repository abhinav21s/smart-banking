"""
Bootstrap script — runs inside Docker after the Data API is healthy.
1. Checks if data already exists (skips generation on restarts).
2. Generates synthetic transactions via the Data API bulk endpoint.
3. Runs the ML training pipeline.

This container exits with code 0 on success, non-zero on failure.
docker-compose will only start ml_api after this exits successfully.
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
MIN_TRANSACTIONS_TO_SKIP = 5000  # if DB already has this many, skip generation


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
    # Check if a trained model already exists
    model_path = os.environ.get("MODEL_PATH", "/app/models/best_model.pkl")
    if os.path.exists(model_path):
        print(f"Model already exists at {model_path} — skipping training.")
        return

    print("Starting ML training pipeline...")
    # Import and run training directly (we're in the same Python environment)
    sys.path.insert(0, "/app")
    from ml_pipeline.train import run_training as train
    train()


if __name__ == "__main__":
    print("=" * 60)
    print("Bootstrapper starting")
    print("=" * 60)

    wait_for_data_api()
    generate_transactions()
    run_training()

    print("=" * 60)
    print("Bootstrap complete. ml_api and dashboard can now start.")
    print("=" * 60)
    sys.exit(0)
