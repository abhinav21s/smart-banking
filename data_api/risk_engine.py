"""
Rule-based risk category assignment for synthetic transaction generation.
Mimics realistic fraud patterns without using an external dataset.
"""
import random


def assign_risk_category(tx: dict) -> int:
    """
    Returns 0 (Normal), 1 (Suspicious), 2 (High Risk), or 3 (Fraudulent)
    based on predefined simulation rules.
    """
    score = 0

    # Amount-based scoring
    if tx["transaction_amount"] > 50000:
        score += 3
    elif tx["transaction_amount"] > 20000:
        score += 2
    elif tx["transaction_amount"] > 5000:
        score += 1

    # Failed login attempts
    if tx["failed_attempts"] >= 5:
        score += 4
    elif tx["failed_attempts"] >= 3:
        score += 2
    elif tx["failed_attempts"] >= 1:
        score += 1

    # Previous fraud history
    if tx["previous_fraud_count"] >= 3:
        score += 5
    elif tx["previous_fraud_count"] >= 1:
        score += 3

    # Device trust
    if tx["device_trust_score"] < 0.2:
        score += 3
    elif tx["device_trust_score"] < 0.5:
        score += 1

    # Location mismatch
    if tx["location_mismatch"]:
        score += 2

    # International transaction
    if tx["international_transaction"]:
        score += 1

    # Odd-hour transactions (11 PM – 4 AM)
    hour = tx["transaction_hour"]
    if 23 <= hour or hour <= 4:
        score += 2

    # Velocity
    if tx["transaction_velocity"] > 10:
        score += 3
    elif tx["transaction_velocity"] > 5:
        score += 1

    # Recent high-frequency transactions
    if tx["transactions_last_24h"] > 20:
        score += 3
    elif tx["transactions_last_24h"] > 10:
        score += 1

    # Young account age
    if tx["account_age_days"] < 30:
        score += 2
    elif tx["account_age_days"] < 90:
        score += 1

    # Map score to class with realistic imbalance
    # Add a small random jitter so boundaries aren't perfectly sharp
    jitter = random.randint(-1, 1)
    total = score + jitter

    if total <= 3:
        return 0  # Normal
    elif total <= 6:
        return 1  # Suspicious
    elif total <= 10:
        return 2  # High Risk
    else:
        return 3  # Fraudulent
