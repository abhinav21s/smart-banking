"""
Synthetic banking transaction generator using Faker.
"""
import uuid
import random
from datetime import datetime, timezone
from faker import Faker
from .models import TRANSACTION_TYPES, RISK_LABELS
from .risk_engine import assign_risk_category

fake = Faker()


def generate_transaction(customer_id: str = None) -> dict:
    cid = customer_id or f"CUST{fake.numerify('######')}"
    tx_type = random.choice(TRANSACTION_TYPES)

    # Weighted realistic amounts per transaction type
    amount_ranges = {
        "UPI": (10, 10000),
        "Debit Card": (100, 50000),
        "Credit Card": (500, 150000),
        "Mobile Banking": (10, 25000),
        "Internet Banking": (1000, 200000),
    }
    lo, hi = amount_ranges[tx_type]
    # Log-normal distribution gives more small transactions
    amount = round(random.lognormvariate(7, 1.5), 2)
    amount = max(lo, min(hi, amount))

    tx = {
        "transaction_id": str(uuid.uuid4()),
        "customer_id": cid,
        "transaction_amount": amount,
        "transaction_type": tx_type,
        "account_age_days": random.randint(0, 3650),
        "transaction_hour": random.randint(0, 23),
        "international_transaction": random.random() < 0.12,
        "failed_attempts": int(random.choices([0, 1, 2, 3, 4, 5, 6], weights=[60, 15, 10, 7, 4, 2, 2])[0]),
        "device_trust_score": round(random.uniform(0.0, 1.0), 4),
        "transactions_last_24h": int(random.choices(
            range(0, 31), weights=[20, 18, 15, 12, 9, 7, 5, 3, 2, 1] + [0.5] * 21
        )[0]),
        "location_mismatch": random.random() < 0.08,
        "previous_fraud_count": int(random.choices([0, 1, 2, 3, 4, 5], weights=[75, 12, 7, 3, 2, 1])[0]),
        "transaction_velocity": round(random.uniform(0.0, 20.0), 4),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    risk = assign_risk_category(tx)
    tx["risk_category"] = risk
    tx["risk_label"] = RISK_LABELS[risk]
    return tx


def generate_bulk(n: int = 10000) -> list[dict]:
    return [generate_transaction() for _ in range(n)]
