import uuid
from fastapi import APIRouter, HTTPException, Query
from datetime import datetime, timezone
from .models import PredictionInput, RISK_LABELS
from .predictor import predict, get_model_version
from .database import get_db

router = APIRouter()


@router.get("/health")
async def health():
    return {"status": "ok", "service": "ml_api", "timestamp": datetime.now(timezone.utc).isoformat()}


@router.post("/api/ml/predict")
async def predict_transaction(payload: PredictionInput):
    db = get_db()
    try:
        result = predict(payload.model_dump())
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")

    transaction_id = str(uuid.uuid4())
    risk_label = RISK_LABELS[result["predicted_class"]]

    response = {
        "transaction_id": transaction_id,
        "predicted_class": result["predicted_class"],
        "risk_category": risk_label,
        "confidence_score": result["confidence_score"],
        "probability_scores": result["probability_scores"],
        "model_version": result["model_version"],
    }

    # Persist prediction
    record = {
        **response,
        "input_features": payload.model_dump(),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    await db.predictions.insert_one({k: v for k, v in record.items() if k != "_id"})
    return response


@router.get("/api/ml/predictions")
async def list_predictions(limit: int = Query(default=100, le=1000), skip: int = 0):
    db = get_db()
    cursor = db.predictions.find({}, {"_id": 0}).sort("created_at", -1).skip(skip).limit(limit)
    records = await cursor.to_list(length=limit)
    total = await db.predictions.count_documents({})
    return {"total": total, "returned": len(records), "predictions": records}


@router.get("/api/ml/metrics")
async def get_metrics():
    db = get_db()
    metrics = await db.model_metrics.find_one({"latest": True}, {"_id": 0})
    if not metrics:
        raise HTTPException(status_code=404, detail="No model metrics found. Run the training pipeline first.")
    return metrics
