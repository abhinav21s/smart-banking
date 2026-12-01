"""
Train, compare, and tune four classifiers.
Handles class imbalance with class_weight / scale_pos_weight.
Selects best model by macro F1-score.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings("ignore")


MODELS = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        multi_class="multinomial",
        solver="lbfgs",
        random_state=42,
    ),
    "Decision Tree": DecisionTreeClassifier(
        class_weight="balanced",
        max_depth=12,
        min_samples_split=10,
        random_state=42,
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        max_depth=15,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1,
    ),
    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        use_label_encoder=False,
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
    ),
}


def evaluate_model(model, X_train, X_test, y_train, y_test, name: str) -> dict:
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
    rec = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_test, y_pred).tolist()
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

    try:
        roc_auc = roc_auc_score(
            y_test, y_proba, multi_class="ovr", average="macro"
        )
    except Exception:
        roc_auc = None

    # Per-class F1
    per_class_f1 = {}
    for cls in range(4):
        cls_f1 = report.get(str(cls), {}).get("f1-score", 0.0)
        per_class_f1[str(cls)] = round(cls_f1, 4)  # string keys required by MongoDB/BSON

    metrics = {
        "model_name": name,
        "accuracy": round(acc, 4),
        "macro_precision": round(prec, 4),
        "macro_recall": round(rec, 4),
        "macro_f1": round(f1, 4),
        "roc_auc": round(roc_auc, 4) if roc_auc else None,
        "confusion_matrix": cm,
        "classification_report": report,
        "per_class_f1": per_class_f1,
    }

    print(f"\n--- {name} ---")
    print(f"  Accuracy:       {acc:.4f}")
    print(f"  Macro Precision:{prec:.4f}")
    print(f"  Macro Recall:   {rec:.4f}")
    print(f"  Macro F1:       {f1:.4f}")
    if roc_auc:
        print(f"  ROC-AUC:        {roc_auc:.4f}")
    print(f"  Confusion Matrix:\n{np.array(cm)}")

    return metrics, model


def train_all_models(X_train, X_test, y_train, y_test) -> tuple[dict, object, str]:
    """
    Trains all four models, returns all metrics, the best model, and its name.
    """
    all_metrics = {}
    trained_models = {}

    for name, clf in MODELS.items():
        print(f"\nTraining {name}...")
        metrics, trained_clf = evaluate_model(clf, X_train, X_test, y_train, y_test, name)
        all_metrics[name] = metrics
        trained_models[name] = trained_clf

    best_name = max(all_metrics, key=lambda k: all_metrics[k]["macro_f1"])
    print(f"\n✓ Best model by macro F1: {best_name} ({all_metrics[best_name]['macro_f1']:.4f})")
    return all_metrics, trained_models[best_name], best_name
