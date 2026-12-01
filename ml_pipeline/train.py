"""
Main training script. Run this after generating transactions.

Usage:
    python -m ml_pipeline.train
"""
import os
import json
import joblib
import mlflow
import mlflow.sklearn
from pathlib import Path
from datetime import datetime, timezone
from sklearn.model_selection import train_test_split
from pymongo import MongoClient

from .config import settings, MODELS_DIR, TARGET_COLUMN
from .data_loader import load_transactions
from .preprocessing import prepare_features, build_preprocessing_pipeline
from .eda import run_eda
from .trainer import train_all_models


def save_metrics_to_mongo(all_metrics: dict, best_model_name: str):
    client = MongoClient(settings.mongo_uri)
    db = client[settings.mongo_db]
    # Unset previous "latest" flag
    db.model_metrics.update_many({"latest": True}, {"$set": {"latest": False}})
    record = {
        "latest": True,
        "best_model": best_model_name,
        "all_models": all_metrics,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    db.model_metrics.insert_one({k: v for k, v in record.items() if k != "_id"})
    client.close()
    print("Model metrics saved to MongoDB.")


def run_training():
    print("=" * 60)
    print("Smart Banking – ML Training Pipeline")
    print("=" * 60)

    # 1. Load data
    df = load_transactions()

    # 2. EDA
    run_eda(df)

    # 3. Feature preparation
    X, y = prepare_features(df)

    # 4. Stratified split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"Train: {len(X_train)} | Test: {len(X_test)}")

    # 5. Build and fit preprocessing pipeline
    preprocessor = build_preprocessing_pipeline()
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)
    print("Preprocessing pipeline fitted.")

    # 6. MLflow tracking
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment("banking_risk_classification")

    with mlflow.start_run(run_name=f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
        # 7. Train all models
        all_metrics, best_model, best_name = train_all_models(
            X_train_proc, X_test_proc, y_train, y_test
        )

        # 8. Log to MLflow
        best = all_metrics[best_name]
        mlflow.log_param("best_model", best_name)
        mlflow.log_metric("accuracy", best["accuracy"])
        mlflow.log_metric("macro_f1", best["macro_f1"])
        mlflow.log_metric("macro_precision", best["macro_precision"])
        mlflow.log_metric("macro_recall", best["macro_recall"])
        if best["roc_auc"]:
            mlflow.log_metric("roc_auc", best["roc_auc"])

        for name, m in all_metrics.items():
            safe = name.replace(" ", "_").lower()
            mlflow.log_metric(f"{safe}_accuracy", m["accuracy"])
            mlflow.log_metric(f"{safe}_macro_f1", m["macro_f1"])

        mlflow.sklearn.log_model(best_model, "best_model")

    # 9. Save artifacts
    model_path = Path(settings.model_path)
    pipeline_path = Path(settings.pipeline_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_model, model_path)
    joblib.dump(preprocessor, pipeline_path)

    version = datetime.now().strftime("%Y%m%d_%H%M%S")
    (model_path.parent / "model_version.txt").write_text(version)

    print(f"\nBest model saved → {model_path}")
    print(f"Preprocessing pipeline saved → {pipeline_path}")
    print(f"Model version: {version}")

    # 10. Save metrics to MongoDB
    save_metrics_to_mongo(all_metrics, best_name)

    # 11. Summary
    print("\n" + "=" * 60)
    print("Training complete.")
    print(f"Best model : {best_name}")
    print(f"Macro F1   : {best['macro_f1']}")
    print(f"Accuracy   : {best['accuracy']}")
    print("=" * 60)


if __name__ == "__main__":
    run_training()
