"""
Fetches transaction records from MongoDB for training.
"""
import pandas as pd
from pymongo import MongoClient
from .config import settings, FEATURE_COLUMNS, TARGET_COLUMN


def load_transactions() -> pd.DataFrame:
    client = MongoClient(settings.mongo_uri)
    db = client[settings.mongo_db]
    projection = {col: 1 for col in FEATURE_COLUMNS + [TARGET_COLUMN]}
    projection["_id"] = 0
    records = list(db.transactions.find({}, projection))
    client.close()

    if not records:
        raise ValueError(
            "No transactions found in MongoDB. "
            "Run the bulk generation endpoint first: POST /api/transactions/generate/bulk"
        )

    df = pd.DataFrame(records)
    print(f"Loaded {len(df)} transactions from MongoDB.")
    return df
