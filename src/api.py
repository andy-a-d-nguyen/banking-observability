import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

from src.agent import rca_agent

app = FastAPI(title="Banking Observability & Predictive Intelligence API")

PROC_DIR = Path("data/processed")
MODEL_DIR = Path("models")

forecaster = joblib.load(MODEL_DIR / "forecaster.joblib")
classifier = joblib.load(MODEL_DIR / "criticality_classifier.joblib")
anomaly_detector = joblib.load(MODEL_DIR / "anomaly_detector.joblib")
tfidf = joblib.load(MODEL_DIR / "log_tfidf.joblib")
kmeans = joblib.load(MODEL_DIR / "log_kmeans.joblib")

with open(MODEL_DIR / "log_cluster_map.json") as f:
    cluster_map = json.load(f)

with open(MODEL_DIR / "model_metrics.json") as f:
    model_metrics = json.load(f)


class LogInput(BaseModel):
    message: str


class RcaQuery(BaseModel):
    query: str


@app.get("/health")
def health():
    return {"status": "ok", "model": "us.amazon.ergo-1.0"}


@app.get("/kpis")
def get_kpis(limit: int = 60):
    df = pd.read_parquet(PROC_DIR / "unified_kpis.parquet").tail(limit).copy()

    # Build lag features for inference
    for col in [
        "cpu_usage",
        "memory_usage",
        "api_latency_ms",
        "tx_success_rate",
        "error_rate",
    ]:
        df[f"{col}_lag1"] = df[col].shift(1).bfill()
        df[f"{col}_lag2"] = df[col].shift(2).bfill()

    X = df[model_metrics["feature_columns"]]
    preds = forecaster.predict(X)
    df["pred_tx_success_rate"] = np.round(preds[:, 0], 2)
    df["pred_api_latency_ms"] = np.round(preds[:, 1], 2)
    df["pred_cpu_usage"] = np.round(preds[:, 2], 2)

    df["criticality_code"] = classifier.predict(X)
    crit_names = {0: "Normal", 1: "Warning", 2: "Critical"}
    df["criticality"] = df["criticality_code"].map(crit_names)

    iso_cols = [
        "cpu_usage",
        "memory_usage",
        "error_rate",
        "api_latency_ms",
        "tx_success_rate",
    ]
    df["is_anomaly"] = anomaly_detector.predict(df[iso_cols]) == -1

    df["timestamp"] = df["timestamp"].astype(str)
    return {
        "metrics": model_metrics,
        "records": df.to_dict(orient="records"),
    }


@app.get("/logs")
def get_clustered_logs():
    with open(PROC_DIR / "clustered_logs.json") as f:
        return {"logs": json.load(f)}


@app.post("/logs/classify")
def classify_single_log(payload: LogInput):
    vec = tfidf.transform([payload.message])
    cid = str(int(kmeans.predict(vec)[0]))
    return {"message": payload.message, "category": cluster_map[cid]}


@app.post("/rca")
def run_rca(payload: RcaQuery):
    kpi_data = get_kpis(limit=10)["records"]
    latest = kpi_data[-1]
    anomalies = sum(1 for r in kpi_data if r["is_anomaly"])

    live_summary = (
        f"Latest Telemetry -> CPU: {latest['cpu_usage']:.1f}%, Memory: {latest['memory_usage']:.1f}%, "
        f"Error Rate: {latest['error_rate']:.2f}%, API Latency: {latest['api_latency_ms']:.1f}ms, "
        f"Tx Success Rate: {latest['tx_success_rate']:.2f}%, Criticality: {latest['criticality']}. "
        f"Forecasted Next-Window -> Tx Success: {latest['pred_tx_success_rate']}%, "
        f"Latency: {latest['pred_api_latency_ms']}ms. Recent Anomalies in Window: {anomalies}/10."
    )

    result = rca_agent.invoke(
        {
            "query": payload.query,
            "live_context": live_summary,
            "retrieved_docs": [],
            "rca_report": "",
        }
    )
    return {
        "rca_report": result["rca_report"],
        "sources": result["retrieved_docs"],
    }
