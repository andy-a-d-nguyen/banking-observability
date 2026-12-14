import hmac
import os
from urllib.parse import urljoin

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

st.set_page_config(
    page_title="Banking Operations Observability",
    page_icon="🏦",
    layout="wide",
)

API_URL = os.getenv("API_URL", "http://backend:8000").rstrip("/")


def check_password() -> bool:
    """Gate dashboard access behind UI_USERNAME and UI_PASSWORD before loading data."""
    expected_user = os.getenv("UI_USERNAME", "admin")
    expected_pass = os.getenv("UI_PASSWORD")

    if not expected_pass:
        st.error("UI_PASSWORD is not set in the environment.")
        st.stop()

    if st.session_state.get("authenticated", False):
        return True

    st.title("Banking Operations Observability — Sign In")
    with st.form("login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign In")

    if submitted:
        user_ok = hmac.compare_digest(username, expected_user)
        pass_ok = hmac.compare_digest(password, expected_pass)
        if user_ok and pass_ok:
            st.session_state["authenticated"] = True
            st.rerun()
        else:
            st.error("Invalid username or password.")

    return False


if not check_password():
    st.stop()

with st.sidebar:
    st.caption(f"Signed in as `{os.getenv('UI_USERNAME', 'admin')}`")
    if st.button("Log out"):
        st.session_state["authenticated"] = False
        st.rerun()
    limit = st.slider(
        "KPI history rows", min_value=20, max_value=300, value=60, step=10
    )
    if st.button("Refresh data"):
        st.cache_data.clear()


@st.cache_data(ttl=15)
def fetch_kpis(row_limit: int) -> pd.DataFrame:
    resp = requests.get(f"{API_URL}/kpis", params={"limit": row_limit}, timeout=15)
    resp.raise_for_status()
    payload = resp.json()

    if isinstance(payload, dict):
        for key in ("data", "records", "items", "kpis", "rows"):
            if isinstance(payload.get(key), list):
                return pd.DataFrame(payload[key])
        # Column-oriented dict where each column maps index -> value (e.g. {"cpu_usage": {"0": 51.2}})
        if payload and all(isinstance(v, dict) for v in payload.values()):
            return pd.DataFrame.from_dict(payload, orient="columns")
        return pd.DataFrame([payload])

    if isinstance(payload, list):
        return pd.DataFrame(payload)

    return pd.DataFrame()


@st.cache_data(ttl=30)
def fetch_health() -> dict:
    resp = requests.get(f"{API_URL}/health", timeout=10)
    resp.raise_for_status()
    return resp.json()


def trigger_rca(query: str, row_limit: int) -> dict:
    endpoint = urljoin(f"{API_URL}/", "rca")
    resp = requests.post(
        endpoint,
        json={"query": query, "limit": row_limit},
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()


st.title("Banking Operations Observability")

try:
    health = fetch_health()
    st.caption(
        f"Backend status: `{health.get('status', 'ok')}` | Region: `{health.get('region', 'us-east-2')}`"
    )
except requests.RequestException as exc:
    st.warning(f"Backend health check unavailable: {exc}")

try:
    kpi_df = fetch_kpis(limit)
except requests.RequestException as exc:
    st.error(f"Failed to fetch KPIs from `{API_URL}/kpis`: {exc}")
    st.stop()

if kpi_df.empty:
    st.info("No KPI records available yet.")
    st.stop()

latest = kpi_df.iloc[-1]
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("TX Success Rate", f"{latest.get('tx_success_rate', 0):.2f}%")
c2.metric("API Latency", f"{latest.get('api_latency_ms', 0):.1f} ms")
c3.metric("Error Rate", f"{latest.get('error_rate', 0):.2f}%")
c4.metric("CPU Usage", f"{latest.get('cpu_usage', 0):.1f}%")
c5.metric("Memory Usage", f"{latest.get('memory_usage', 0):.1f}%")

x_axis = "timestamp" if "timestamp" in kpi_df.columns else kpi_df.index
metric_cols = [
    c
    for c in [
        "tx_success_rate",
        "api_latency_ms",
        "error_rate",
        "cpu_usage",
        "memory_usage",
    ]
    if c in kpi_df.columns
]

if metric_cols:
    melted = kpi_df.melt(
        id_vars=[x_axis] if x_axis in kpi_df.columns else None,
        value_vars=metric_cols,
        var_name="metric",
        value_name="value",
    )
    fig = px.line(
        melted, x=x_axis, y="value", color="metric", facet_row="metric", height=700
    )
    fig.update_yaxes(matches=None)
    st.plotly_chart(fig, use_container_width=True)

with st.expander("Recent KPI Rows", expanded=False):
    st.dataframe(kpi_df.tail(25), use_container_width=True)

st.divider()
st.subheader("Agentic Root Cause Analysis (RCA)")

default_query = (
    "Investigate recent API latency, CPU/memory pressure, and error rate spikes "
    "and assess impact on NEFT, IMPS, and RTGS payment channels."
)
rca_query = st.text_area("Incident / RCA Query", value=default_query, height=90)

if st.button("Run Agentic RCA", type="primary"):
    if not rca_query.strip():
        st.warning("Enter an RCA query before running analysis.")
    else:
        with st.spinner(
            "Running LangGraph RCA workflow against telemetry, logs, and Bedrock..."
        ):
            try:
                rca_result = trigger_rca(rca_query.strip(), limit)
                report_text = (
                    rca_result.get("rca_report")
                    or rca_result.get("report")
                    or rca_result.get("analysis")
                    or str(rca_result)
                )
                st.markdown(report_text)
            except requests.RequestException as exc:
                st.error(f"RCA request failed: {exc}")
