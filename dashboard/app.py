import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime

from dashboard.api_client import (
    get_transactions, generate_single_transaction, bulk_generate_transactions,
    predict_transaction, get_predictions, get_ml_metrics,
    get_data_api_health, get_ml_api_health,
)
from dashboard.charts import (
    risk_distribution_pie, transaction_amount_histogram, transaction_type_bar,
    hourly_transaction_line, confusion_matrix_heatmap, model_comparison_bar,
    per_class_f1_bar, prediction_confidence_gauge, probability_scores_bar,
)
from dashboard.config import RISK_COLORS, RISK_LABELS, TRANSACTION_TYPES

st.set_page_config(
    page_title="Smart Banking – Risk Dashboard",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Sidebar ──────────────────────────────────────────────────────────────────
st.sidebar.title("🏦 Smart Banking")
st.sidebar.markdown("Transaction Risk Classification")

page = st.sidebar.radio(
    "Navigate",
    ["Overview", "Transactions", "ML Models", "Predict", "Prediction History", "Generate Data"],
)

data_health = get_data_api_health()
ml_health = get_ml_api_health()

data_status = "🟢 Online" if data_health else "🔴 Offline"
ml_status = "🟢 Online" if ml_health else "🔴 Offline"
st.sidebar.markdown("---")
st.sidebar.markdown(f"**Data API:** {data_status}")
st.sidebar.markdown(f"**ML API:** {ml_status}")


# ── Helper ───────────────────────────────────────────────────────────────────
def load_transactions_df() -> pd.DataFrame | None:
    resp = get_transactions(limit=5000)
    if resp and resp.get("transactions"):
        df = pd.DataFrame(resp["transactions"])
        df["risk_label"] = df["risk_category"].map(RISK_LABELS)
        return df
    return None


# ════════════════════════════════════════════════════════════════════════════
# PAGE: Overview
# ════════════════════════════════════════════════════════════════════════════
if page == "Overview":
    st.title("🏦 Smart Banking – Risk Dashboard")
    st.markdown("Real-time transaction risk classification powered by Machine Learning.")

    df = load_transactions_df()

    if df is None or df.empty:
        st.warning("No transactions found. Use the **Generate Data** page to create transactions.")
        st.stop()

    total = len(df)
    normal_cnt = int((df["risk_category"] == 0).sum())
    suspicious_cnt = int((df["risk_category"] == 1).sum())
    high_risk_cnt = int((df["risk_category"] == 2).sum())
    fraud_cnt = int((df["risk_category"] == 3).sum())

    # KPI metrics
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Transactions", f"{total:,}")
    c2.metric("Normal", f"{normal_cnt:,}", delta=f"{normal_cnt/total:.1%}")
    c3.metric("Suspicious", f"{suspicious_cnt:,}", delta=f"{suspicious_cnt/total:.1%}")
    c4.metric("High Risk", f"{high_risk_cnt:,}", delta=f"{high_risk_cnt/total:.1%}")
    c5.metric("Fraudulent", f"{fraud_cnt:,}", delta=f"{fraud_cnt/total:.1%}")

    st.markdown("---")

    col_left, col_right = st.columns(2)
    with col_left:
        st.plotly_chart(risk_distribution_pie(df), use_container_width=True)
    with col_right:
        st.plotly_chart(transaction_amount_histogram(df), use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.plotly_chart(transaction_type_bar(df), use_container_width=True)
    with col_b:
        st.plotly_chart(hourly_transaction_line(df), use_container_width=True)

    st.subheader("Transaction Amount Statistics")
    amt_stats = df.groupby("risk_label")["transaction_amount"].agg(["mean", "median", "max", "min"]).round(2)
    amt_stats.columns = ["Mean (₹)", "Median (₹)", "Max (₹)", "Min (₹)"]
    st.dataframe(amt_stats, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# PAGE: Transactions
# ════════════════════════════════════════════════════════════════════════════
elif page == "Transactions":
    st.title("📋 Transaction History")

    df = load_transactions_df()
    if df is None or df.empty:
        st.warning("No transactions found.")
        st.stop()

    # Filters
    col1, col2, col3 = st.columns(3)
    with col1:
        risk_filter = st.multiselect("Risk Category", options=list(RISK_LABELS.values()), default=list(RISK_LABELS.values()))
    with col2:
        type_filter = st.multiselect("Transaction Type", options=TRANSACTION_TYPES, default=TRANSACTION_TYPES)
    with col3:
        amt_max = st.number_input("Max Amount (₹)", value=float(df["transaction_amount"].max()), step=1000.0)

    filtered = df[
        (df["risk_label"].isin(risk_filter)) &
        (df["transaction_type"].isin(type_filter)) &
        (df["transaction_amount"] <= amt_max)
    ]

    st.caption(f"Showing {len(filtered):,} of {len(df):,} transactions")
    display_cols = [
        "transaction_id", "customer_id", "transaction_amount", "transaction_type",
        "risk_label", "transaction_hour", "failed_attempts", "device_trust_score",
        "international_transaction", "location_mismatch", "created_at",
    ]
    available = [c for c in display_cols if c in filtered.columns]
    st.dataframe(filtered[available], use_container_width=True, height=500)


# ════════════════════════════════════════════════════════════════════════════
# PAGE: ML Models
# ════════════════════════════════════════════════════════════════════════════
elif page == "ML Models":
    st.title("🤖 ML Model Performance")

    metrics = get_ml_metrics()
    if not metrics:
        st.warning("No model metrics available. Run the ML training pipeline first:\n\n`python -m ml_pipeline.train`")
        st.stop()

    best = metrics.get("best_model", "N/A")
    all_models = metrics.get("all_models", {})
    trained_at = metrics.get("trained_at", "N/A")

    st.success(f"**Best Model:** {best}  |  Trained at: {trained_at}")

    if all_models:
        # Summary table
        rows = []
        for name, m in all_models.items():
            rows.append({
                "Model": name,
                "Accuracy": m.get("accuracy"),
                "Macro Precision": m.get("macro_precision"),
                "Macro Recall": m.get("macro_recall"),
                "Macro F1": m.get("macro_f1"),
                "ROC-AUC": m.get("roc_auc"),
            })
        st.dataframe(pd.DataFrame(rows).set_index("Model"), use_container_width=True)

        st.markdown("---")
        st.plotly_chart(model_comparison_bar(all_models), use_container_width=True)
        st.plotly_chart(per_class_f1_bar(all_models), use_container_width=True)

        st.markdown("---")
        st.subheader("Confusion Matrices")
        cols = st.columns(2)
        for idx, (name, m) in enumerate(all_models.items()):
            cm = m.get("confusion_matrix")
            if cm:
                with cols[idx % 2]:
                    st.plotly_chart(confusion_matrix_heatmap(cm, name), use_container_width=True)

        st.markdown("---")
        st.subheader("Classification Reports")
        for name, m in all_models.items():
            with st.expander(f"📄 {name}"):
                report = m.get("classification_report", {})
                if report:
                    rows = []
                    label_map = {"0": "Normal", "1": "Suspicious", "2": "High Risk", "3": "Fraudulent"}
                    for key in ["0", "1", "2", "3", "macro avg", "weighted avg"]:
                        if key in report:
                            r = report[key]
                            rows.append({
                                "Class": label_map.get(key, key),
                                "Precision": round(r.get("precision", 0), 4),
                                "Recall": round(r.get("recall", 0), 4),
                                "F1-Score": round(r.get("f1-score", 0), 4),
                                "Support": int(r.get("support", 0)),
                            })
                    st.dataframe(pd.DataFrame(rows).set_index("Class"), use_container_width=True)

        st.markdown("---")
        st.info(
            "**Why accuracy alone is insufficient for imbalanced fraud classification:**\n\n"
            "In a dataset where ~70% of transactions are Normal, a model that always predicts "
            "'Normal' would achieve 70%+ accuracy yet never detect a single fraud case. "
            "Macro F1-score, per-class precision/recall, and ROC-AUC evaluate performance "
            "uniformly across all four risk classes, ensuring the model genuinely learns to "
            "distinguish fraudulent and high-risk transactions rather than simply optimising "
            "for the majority class."
        )


# ════════════════════════════════════════════════════════════════════════════
# PAGE: Predict
# ════════════════════════════════════════════════════════════════════════════
elif page == "Predict":
    st.title("🔮 Predict Transaction Risk")
    st.markdown("Enter transaction details to get a real-time risk prediction.")

    with st.form("predict_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            transaction_amount = st.number_input("Transaction Amount (₹)", min_value=1.0, value=5000.0, step=100.0)
            transaction_type = st.selectbox("Transaction Type", TRANSACTION_TYPES)
            account_age_days = st.number_input("Account Age (days)", min_value=0, value=365)
            transaction_hour = st.slider("Transaction Hour", 0, 23, 14)

        with col2:
            international_transaction = st.checkbox("International Transaction")
            location_mismatch = st.checkbox("Location Mismatch")
            failed_attempts = st.number_input("Failed Attempts", min_value=0, max_value=20, value=0)
            device_trust_score = st.slider("Device Trust Score", 0.0, 1.0, 0.8, step=0.01)

        with col3:
            transactions_last_24h = st.number_input("Transactions (Last 24h)", min_value=0, value=3)
            previous_fraud_count = st.number_input("Previous Fraud Count", min_value=0, value=0)
            transaction_velocity = st.number_input("Transaction Velocity", min_value=0.0, value=1.5, step=0.1)

        submitted = st.form_submit_button("🔍 Predict Risk", use_container_width=True)

    if submitted:
        payload = {
            "transaction_amount": transaction_amount,
            "transaction_type": transaction_type,
            "account_age_days": account_age_days,
            "transaction_hour": transaction_hour,
            "international_transaction": international_transaction,
            "failed_attempts": failed_attempts,
            "device_trust_score": device_trust_score,
            "transactions_last_24h": int(transactions_last_24h),
            "location_mismatch": location_mismatch,
            "previous_fraud_count": int(previous_fraud_count),
            "transaction_velocity": transaction_velocity,
        }
        with st.spinner("Predicting..."):
            result = predict_transaction(payload)

        if result:
            risk_label = result["risk_category"]
            color = RISK_COLORS.get(risk_label, "#95a5a6")

            st.markdown(f"""
            <div style="background:{color}22;border-left:5px solid {color};padding:16px;border-radius:6px;margin:12px 0;">
                <h2 style="color:{color};margin:0;">⚠️ {risk_label}</h2>
                <p style="margin:4px 0;">Transaction ID: <code>{result['transaction_id']}</code></p>
                <p style="margin:4px 0;">Predicted Class: <strong>{result['predicted_class']}</strong> &nbsp;|&nbsp; 
                   Model Version: <strong>{result['model_version']}</strong></p>
            </div>
            """, unsafe_allow_html=True)

            col_gauge, col_proba = st.columns(2)
            with col_gauge:
                st.plotly_chart(
                    prediction_confidence_gauge(result["confidence_score"], risk_label),
                    use_container_width=True,
                )
            with col_proba:
                st.plotly_chart(
                    probability_scores_bar(result["probability_scores"]),
                    use_container_width=True,
                )


# ════════════════════════════════════════════════════════════════════════════
# PAGE: Prediction History
# ════════════════════════════════════════════════════════════════════════════
elif page == "Prediction History":
    st.title("📜 Prediction History")

    resp = get_predictions(limit=200)
    if not resp or not resp.get("predictions"):
        st.info("No predictions yet. Use the **Predict** page to make predictions.")
        st.stop()

    preds = resp["predictions"]
    st.caption(f"Showing {len(preds):,} of {resp.get('total', len(preds)):,} predictions")

    rows = []
    for p in preds:
        rows.append({
            "Transaction ID": p.get("transaction_id", ""),
            "Risk Category": p.get("risk_category", ""),
            "Predicted Class": p.get("predicted_class", ""),
            "Confidence": f"{p.get('confidence_score', 0):.2%}",
            "Model Version": p.get("model_version", ""),
            "Timestamp": p.get("created_at", ""),
        })

    df_preds = pd.DataFrame(rows)
    st.dataframe(df_preds, use_container_width=True, height=500)

    if rows:
        risk_counts = df_preds["Risk Category"].value_counts().reset_index()
        risk_counts.columns = ["Risk Category", "Count"]
        import plotly.express as px
        fig = px.pie(
            risk_counts, names="Risk Category", values="Count",
            title="Prediction Distribution",
            color="Risk Category",
            color_discrete_map=RISK_COLORS,
        )
        st.plotly_chart(fig, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════
# PAGE: Generate Data
# ════════════════════════════════════════════════════════════════════════════
elif page == "Generate Data":
    st.title("⚡ Generate Transaction Data")

    st.subheader("Bulk Generation")
    st.markdown("Generate and store synthetic transactions directly into MongoDB.")
    count = st.slider("Number of transactions to generate", min_value=1000, max_value=20000, value=10000, step=1000)
    if st.button("🚀 Generate Bulk Transactions", use_container_width=True):
        with st.spinner(f"Generating {count:,} transactions..."):
            result = bulk_generate_transactions(count)
        if result:
            st.success(f"✅ {result.get('message', 'Done')}")

    st.markdown("---")
    st.subheader("Single Transaction")
    st.markdown("Add a single manually-defined transaction.")

    with st.form("single_gen_form"):
        col1, col2 = st.columns(2)
        with col1:
            s_amount = st.number_input("Amount (₹)", min_value=1.0, value=1500.0, step=100.0)
            s_type = st.selectbox("Type", TRANSACTION_TYPES)
            s_age = st.number_input("Account Age (days)", min_value=0, value=180)
            s_hour = st.slider("Hour", 0, 23, 10)
            s_intl = st.checkbox("International")
        with col2:
            s_failed = st.number_input("Failed Attempts", min_value=0, value=0)
            s_trust = st.slider("Device Trust Score", 0.0, 1.0, 0.9)
            s_last24 = st.number_input("Transactions Last 24h", min_value=0, value=2)
            s_mismatch = st.checkbox("Location Mismatch")
            s_fraud_cnt = st.number_input("Previous Fraud Count", min_value=0, value=0)
        s_velocity = st.number_input("Transaction Velocity", min_value=0.0, value=1.0, step=0.1)
        gen_submitted = st.form_submit_button("Add Transaction", use_container_width=True)

    if gen_submitted:
        payload = {
            "transaction_amount": s_amount,
            "transaction_type": s_type,
            "account_age_days": s_age,
            "transaction_hour": s_hour,
            "international_transaction": s_intl,
            "failed_attempts": int(s_failed),
            "device_trust_score": s_trust,
            "transactions_last_24h": int(s_last24),
            "location_mismatch": s_mismatch,
            "previous_fraud_count": int(s_fraud_cnt),
            "transaction_velocity": s_velocity,
        }
        result = generate_single_transaction(payload)
        if result:
            st.success(f"Transaction created: `{result.get('transaction_id')}` — **{result.get('risk_label')}**")
