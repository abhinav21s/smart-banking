from fastapi import APIRouter, HTTPException, Query
from datetime import datetime, timezone
from .models import TransactionInput, RISK_LABELS
from .generator import generate_transaction, generate_bulk
from .database import get_db
from .risk_engine import assign_risk_category

router = APIRouter()


@router.get("/health")
async def health():
    return {"status": "ok", "service": "data_api", "timestamp": datetime.now(timezone.utc).isoformat()}


@router.post("/api/transactions/generate")
async def create_transaction(payload: TransactionInput):
    db = get_db()
    tx = payload.model_dump()
    # Build a full transaction record from the input
    import uuid
    tx["transaction_id"] = str(uuid.uuid4())
    tx["created_at"] = datetime.now(timezone.utc).isoformat()
    risk = assign_risk_category(tx)
    tx["risk_category"] = risk
    tx["risk_label"] = RISK_LABELS[risk]
    if not tx.get("customer_id"):
        from faker import Faker
        tx["customer_id"] = f"CUST{Faker().numerify('######')}"
    await db.transactions.insert_one({k: v for k, v in tx.items() if k != "_id"})
    return tx


@router.post("/api/transactions/generate/bulk")
async def bulk_generate(count: int = Query(default=10000, ge=1, le=20000)):
    db = get_db()
    records = generate_bulk(count)
    await db.transactions.insert_many(records)
    return {"inserted": len(records), "message": f"Generated and stored {len(records)} transactions."}


@router.get("/api/transactions")
async def list_transactions(limit: int = Query(default=100, le=5000), skip: int = 0):
    db = get_db()
    cursor = db.transactions.find({}, {"_id": 0}).skip(skip).limit(limit)
    records = await cursor.to_list(length=limit)
    total = await db.transactions.count_documents({})
    return {"total": total, "returned": len(records), "transactions": records}


@router.get("/api/transactions/{transaction_id}")
async def get_transaction(transaction_id: str):
    db = get_db()
    tx = await db.transactions.find_one({"transaction_id": transaction_id}, {"_id": 0})
    if not tx:
        raise HTTPException(status_code=404, detail="Transaction not found")
    return tx
