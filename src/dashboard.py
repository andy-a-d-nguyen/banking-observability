import os

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://backend:8000")

st.set_page_config(page_title="Digital Banking Observability AI", layout="wide")
st.title("Digital Banking Operations Observability & Predictive Intelligence")

# Fetch KPI data
resp = requests.get(f"{API_URL}/kpis?limit=60", timeout=15).json()
df = pd.DataFrame(resp["records"])
metrics = resp["metrics"]
latest = df.iloc[-1]

# Top KPI Cards
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric(
    "Tx Success Rate",
    f"{latest['tx_success_rate']:.2f}%",
    f"Forecast: {latest['pred_tx_success_rate']}%",
)
c2.metric(
    "API Latency",
    f"{latest['api_latency_ms']:.0f} ms",
    f"Forecast: {latest['pred_api_latency_ms']} ms",
)
c3.metric(
    "CPU Utilization",
    f"{latest['cpu_usage']:.1f}%",
    f"Forecast: {latest['pred_cpu_usage']}%",
)
c4.metric("Incident Criticality", latest["criticality"])
c5.metric("Anomalies (Last 60m)", int(df["is_anomaly"].sum()))

with st.expander("Model Evaluation Benchmarks (Task 2)"):
    st.json(metrics)

tab1, tab2, tab3 = st.tabs(
    [
        "Real-Time & Forecasted KPIs",
        "Log Clustering & Classification",
        "Agentic AI Root Cause Assistant (Amazon Ergo)",
    ]
)

with tab1:
    col_a, col_b = st.columns(2)
    with col_a:
        fig_tx = px.line(
            df,
            x="timestamp",
            y=["tx_success_rate", "pred_tx_success_rate"],
            title="Transaction Success Rate: Actual vs. Predicted (%)",
        )
        st.plotly_chart(fig_tx, use_container_width=True)
    with col_b:
        fig_lat = px.line(
            df,
            x="timestamp",
            y=["api_latency_ms", "pred_api_latency_ms"],
            title="API Latency: Actual vs. Predicted (ms)",
        )
        st.plotly_chart(fig_lat, use_container_width=True)

with tab2:
    logs_data = requests.get(f"{API_URL}/logs", timeout=15).json()["logs"]
    logs_df = pd.DataFrame(logs_data)
    st.subheader("Clustered Application Logs")
    st.bar_chart(logs_df["category"].value_counts())
    st.dataframe(logs_df.head(50), use_container_width=True)

    st.subheader("Live Log Classifier")
    sample_log = st.text_input(
        "Test a raw log line:",
        "ERROR [IMPS-Gateway] DB connection pool timeout after 5000ms",
    )
    if st.button("Classify Log"):
        res = requests.post(
            f"{API_URL}/logs/classify", json={"message": sample_log}, timeout=15
        ).json()
        st.info(f"Assigned Issue Category: **{res['category']}**")

with tab3:
    st.subheader("Autonomous Root Cause Analysis (LangGraph + Amazon Ergo-1.0)")
    user_q = st.text_area(
        "Ask about current anomalies, degradation risk, or payment channel failures:",
        "Why is API latency spiking and how does it affect IMPS/NEFT transaction success rates?",
    )
    if st.button("Run Agentic RCA"):
        with st.spinner(
            "Retrieving historical runbooks & reasoning with Amazon Ergo-1.0..."
        ):
            rca_res = requests.post(
                f"{API_URL}/rca", json={"query": user_q}, timeout=90
            ).json()
            st.markdown(rca_res["rca_report"])
            with st.expander("Retrieved RAG Knowledge Base Sources"):
                for src in rca_res["sources"]:
                    st.write(src)
