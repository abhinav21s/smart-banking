import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dashboard.config import RISK_COLORS


def risk_distribution_pie(df: pd.DataFrame) -> go.Figure:
    counts = df["risk_label"].value_counts().reset_index()
    counts.columns = ["Risk Category", "Count"]
    color_seq = [RISK_COLORS.get(c, "#95a5a6") for c in counts["Risk Category"]]
    fig = px.pie(
        counts, names="Risk Category", values="Count",
        title="Risk Category Distribution",
        color="Risk Category",
        color_discrete_map=RISK_COLORS,
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    return fig


def transaction_amount_histogram(df: pd.DataFrame) -> go.Figure:
    fig = px.histogram(
        df, x="transaction_amount", color="risk_label",
        title="Transaction Amount Distribution by Risk",
        color_discrete_map=RISK_COLORS,
        nbins=50,
        barmode="overlay",
        opacity=0.7,
    )
    fig.update_layout(xaxis_title="Amount (₹)", yaxis_title="Count")
    return fig


def transaction_type_bar(df: pd.DataFrame) -> go.Figure:
    counts = df.groupby(["transaction_type", "risk_label"]).size().reset_index(name="count")
    fig = px.bar(
        counts, x="transaction_type", y="count", color="risk_label",
        title="Transactions by Type and Risk",
        color_discrete_map=RISK_COLORS,
        barmode="stack",
    )
    fig.update_layout(xaxis_title="Transaction Type", yaxis_title="Count")
    return fig


def hourly_transaction_line(df: pd.DataFrame) -> go.Figure:
    counts = df.groupby(["transaction_hour", "risk_label"]).size().reset_index(name="count")
    fig = px.line(
        counts, x="transaction_hour", y="count", color="risk_label",
        title="Transaction Activity by Hour",
        color_discrete_map=RISK_COLORS,
        markers=True,
    )
    fig.update_layout(xaxis_title="Hour of Day", yaxis_title="Count")
    return fig


def confusion_matrix_heatmap(cm: list, model_name: str) -> go.Figure:
    labels = ["Normal", "Suspicious", "High Risk", "Fraudulent"]
    cm_arr = np.array(cm)
    fig = go.Figure(data=go.Heatmap(
        z=cm_arr,
        x=labels,
        y=labels,
        colorscale="Blues",
        text=cm_arr,
        texttemplate="%{text}",
    ))
    fig.update_layout(
        title=f"Confusion Matrix – {model_name}",
        xaxis_title="Predicted",
        yaxis_title="Actual",
    )
    return fig


def model_comparison_bar(all_models: dict) -> go.Figure:
    names, accuracy, macro_f1, roc_auc = [], [], [], []
    for name, m in all_models.items():
        names.append(name)
        accuracy.append(m.get("accuracy", 0))
        macro_f1.append(m.get("macro_f1", 0))
        roc_auc.append(m.get("roc_auc") or 0)

    fig = go.Figure()
    fig.add_trace(go.Bar(name="Accuracy", x=names, y=accuracy, marker_color="#3498db"))
    fig.add_trace(go.Bar(name="Macro F1", x=names, y=macro_f1, marker_color="#2ecc71"))
    fig.add_trace(go.Bar(name="ROC-AUC", x=names, y=roc_auc, marker_color="#9b59b6"))
    fig.update_layout(
        title="Model Performance Comparison",
        barmode="group",
        yaxis=dict(range=[0, 1.05]),
        yaxis_title="Score",
    )
    return fig


def per_class_f1_bar(all_models: dict) -> go.Figure:
    class_labels = ["0 – Normal", "1 – Suspicious", "2 – High Risk", "3 – Fraudulent"]
    fig = go.Figure()
    for name, m in all_models.items():
        pcf1 = m.get("per_class_f1", {})
        values = [pcf1.get(str(i), pcf1.get(i, 0)) for i in range(4)]
        fig.add_trace(go.Bar(name=name, x=class_labels, y=values))
    fig.update_layout(
        title="Per-Class F1-Score by Model",
        barmode="group",
        yaxis=dict(range=[0, 1.05]),
        yaxis_title="F1-Score",
    )
    return fig


def prediction_confidence_gauge(confidence: float, risk_label: str) -> go.Figure:
    color = RISK_COLORS.get(risk_label, "#95a5a6")
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=confidence * 100,
        title={"text": f"Confidence – {risk_label}"},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": color},
            "steps": [
                {"range": [0, 40], "color": "#ecf0f1"},
                {"range": [40, 70], "color": "#bdc3c7"},
                {"range": [70, 100], "color": "#95a5a6"},
            ],
        },
        number={"suffix": "%"},
    ))
    return fig


def probability_scores_bar(proba: dict) -> go.Figure:
    labels = list(proba.keys())
    values = list(proba.values())
    colors = [RISK_COLORS.get(l, "#95a5a6") for l in labels]
    fig = go.Figure(go.Bar(
        x=labels, y=values,
        marker_color=colors,
        text=[f"{v:.2%}" for v in values],
        textposition="outside",
    ))
    fig.update_layout(
        title="Probability Scores per Class",
        yaxis=dict(range=[0, 1.1]),
        yaxis_title="Probability",
    )
    return fig
