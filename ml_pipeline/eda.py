"""
Exploratory Data Analysis – prints summary stats and class distribution.
No plots are saved to avoid unnecessary file dependencies during training.
"""
import pandas as pd
import numpy as np


def run_eda(df: pd.DataFrame, target_col: str = "risk_category"):
    print("\n========== EDA ==========")
    print(f"Dataset shape: {df.shape}")
    print(f"\nData types:\n{df.dtypes}")
    print(f"\nMissing values:\n{df.isnull().sum()}")
    print(f"\nNumerical summary:\n{df.describe()}")

    print(f"\nClass distribution ('{target_col}'):")
    counts = df[target_col].value_counts().sort_index()
    total = len(df)
    for cls, cnt in counts.items():
        label_map = {0: "Normal", 1: "Suspicious", 2: "High Risk", 3: "Fraudulent"}
        pct = cnt / total * 100
        print(f"  Class {cls} ({label_map.get(cls, '?')}): {cnt:>6} ({pct:.2f}%)")

    print(f"\nTransaction type distribution:\n{df['transaction_type'].value_counts()}")
    print("=========================\n")

    imbalance_note = (
        "NOTE: Accuracy alone is insufficient for imbalanced fraud classification.\n"
        "A model predicting 'Normal' for every transaction would achieve high accuracy\n"
        "yet miss all fraud cases. Macro F1-score, per-class precision/recall, and\n"
        "ROC-AUC better capture performance across all four risk classes.\n"
    )
    print(imbalance_note)
