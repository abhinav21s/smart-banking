import requests
import streamlit as st
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dashboard.config import DATA_API_URL, ML_API_URL


def _get(url: str, params: dict = None) -> dict | list | None:
    try:
        r = requests.get(url, params=params, timeout=10)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        st.error(f"Cannot connect to {url}. Make sure the API is running.")
        return None
    except Exception as e:
        st.error(f"API error: {e}")
        return None


def _post(url: str, payload: dict) -> dict | None:
    try:
        r = requests.post(url, json=payload, timeout=15)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        st.error(f"Cannot connect to {url}. Make sure the API is running.")
        return None
    except Exception as e:
        st.error(f"API error: {e}")
        return None


def get_transactions(limit: int = 500) -> dict | None:
    return _get(f"{DATA_API_URL}/api/transactions", params={"limit": limit})


def generate_single_transaction(payload: dict) -> dict | None:
    return _post(f"{DATA_API_URL}/api/transactions/generate", payload)


def bulk_generate_transactions(count: int) -> dict | None:
    return _post(f"{DATA_API_URL}/api/transactions/generate/bulk?count={count}", {})


def predict_transaction(payload: dict) -> dict | None:
    return _post(f"{ML_API_URL}/api/ml/predict", payload)


def get_predictions(limit: int = 200) -> dict | None:
    return _get(f"{ML_API_URL}/api/ml/predictions", params={"limit": limit})


def get_ml_metrics() -> dict | None:
    return _get(f"{ML_API_URL}/api/ml/metrics")


def get_data_api_health() -> dict | None:
    return _get(f"{DATA_API_URL}/health")


def get_ml_api_health() -> dict | None:
    return _get(f"{ML_API_URL}/health")
