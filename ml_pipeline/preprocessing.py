"""
Data cleaning, feature engineering, and preprocessing pipeline construction.
"""
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from .config import FEATURE_COLUMNS, TARGET_COLUMN, CATEGORICAL_FEATURES, NUMERICAL_FEATURES


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Drop duplicates
    before = len(df)
    df.drop_duplicates(inplace=True)
    print(f"Removed {before - len(df)} duplicate rows.")

    # Ensure correct types
    df["international_transaction"] = df["international_transaction"].astype(int)
    df["location_mismatch"] = df["location_mismatch"].astype(int)
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)

    # Handle missing values
    df[NUMERICAL_FEATURES] = df[NUMERICAL_FEATURES].fillna(df[NUMERICAL_FEATURES].median())
    df[CATEGORICAL_FEATURES] = df[CATEGORICAL_FEATURES].fillna("Unknown")

    # Clip outlier amounts to 99th percentile
    p99 = df["transaction_amount"].quantile(0.99)
    df["transaction_amount"] = df["transaction_amount"].clip(upper=p99)

    return df


def build_preprocessing_pipeline() -> ColumnTransformer:
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    cat_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, NUMERICAL_FEATURES),
            ("cat", cat_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    return preprocessor


def prepare_features(df: pd.DataFrame):
    df = clean_data(df)
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()
    return X, y
