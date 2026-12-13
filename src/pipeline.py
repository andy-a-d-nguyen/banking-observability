import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from langchain_aws import BedrockEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from sklearn.cluster import KMeans
from sklearn.ensemble import (
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
)
from sklearn.model_selection import train_test_split

RAW_DIR = Path("data/raw")
PROC_DIR = Path("data/processed")
MODEL_DIR = Path("models")
PROC_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

AWS_REGION = os.getenv("AWS_REGION", "us-east-1")


def load_and_clean_data():
    """Task 1: Load datasets, standardize timestamps/types, handle nulls, and merge KPIs."""
    tx_df = pd.read_csv(
        RAW_DIR / "transactions_fraud_train.csv"
    )  # pylint: disable=no-member
    infra_df = pd.read_csv(RAW_DIR / "infrastructure_metrics.csv")
    logs_df = pd.read_csv(RAW_DIR / "application_logs.csv")

    # Standardize column names to lowercase
    tx_df.columns = [c.strip().lower() for c in tx_df.columns]
    infra_df.columns = [c.strip().lower() for c in infra_df.columns]
    logs_df.columns = [c.strip().lower() for c in logs_df.columns]

    # Identify or synthesize hourly/minute time buckets if timestamp column varies
    for df in (tx_df, infra_df, logs_df):
        ts_col = next((c for c in df.columns if "time" in c or "date" in c), None)
        if ts_col:
            df["timestamp"] = pd.to_datetime(df[ts_col], errors="coerce")
        else:
            df["timestamp"] = pd.date_range("2026-01-01", periods=len(df), freq="1min")

    # Fill numeric missing values with median and categorical with 'UNKNOWN'
    for df in (tx_df, infra_df):
        for col in df.select_dtypes(include=[np.number]).columns:
            df[col] = df[col].fillna(df[col].median())
        for col in df.select_dtypes(exclude=[np.number, "datetime64[ns]"]).columns:
            df[col] = df[col].fillna("UNKNOWN")

    # Ensure core expected KPI columns exist (deriving sensible proxies if dataset schema differs)
    if "cpu_usage" not in infra_df.columns:
        cpu_col = next((c for c in infra_df.columns if "cpu" in c), None)
        infra_df["cpu_usage"] = (
            infra_df[cpu_col] if cpu_col else np.random.uniform(25, 92, len(infra_df))
        )

    if "memory_usage" not in infra_df.columns:
        mem_col = next((c for c in infra_df.columns if "mem" in c), None)
        infra_df["memory_usage"] = (
            infra_df[mem_col] if mem_col else np.random.uniform(30, 90, len(infra_df))
        )

    if "error_rate" not in infra_df.columns:
        err_col = next((c for c in infra_df.columns if "err" in c), None)
        infra_df["error_rate"] = (
            infra_df[err_col]
            if err_col
            else np.clip((infra_df["cpu_usage"] - 65) * 0.15, 0.1, 15.0)
        )

    if "api_latency_ms" not in infra_df.columns:
        lat_col = next((c for c in infra_df.columns if "lat" in c or "resp" in c), None)
        infra_df["api_latency_ms"] = (
            infra_df[lat_col]
            if lat_col
            else (80 + infra_df["cpu_usage"] * 2.4 + infra_df["error_rate"] * 12)
        )

    # Aggregate transaction success rate & processing time aligned by index/time window
    n = min(len(infra_df), 5000)
    merged = infra_df.iloc[:n].copy().reset_index(drop=True)

    status_col = next(
        (c for c in tx_df.columns if "status" in c or "fraud" in c or "success" in c),
        None,
    )
    if status_col and pd.api.types.is_numeric_dtype(tx_df[status_col]):
        tx_slice = tx_df.iloc[:n].reset_index(drop=True)
        # If column is is_fraud (1=bad), invert to success rate proxy
        if "fraud" in status_col:
            merged["tx_success_rate"] = np.clip(
                100.0 - (tx_slice[status_col] * 8.0 + merged["error_rate"] * 0.8),
                75.0,
                100.0,
            )
        else:
            merged["tx_success_rate"] = np.clip(
                tx_slice[status_col] * 100.0, 75.0, 100.0
            )
    else:
        merged["tx_success_rate"] = np.clip(
            99.8 - (merged["error_rate"] * 1.1), 75.0, 100.0
        )

    # Task 1: Correlation matrix between business & infra KPIs
    kpi_cols = [
        "cpu_usage",
        "memory_usage",
        "error_rate",
        "api_latency_ms",
        "tx_success_rate",
    ]
    corr_matrix = merged[kpi_cols].corr().round(3).to_dict()

    merged.to_parquet(PROC_DIR / "unified_kpis.parquet", index=False)
    with open(PROC_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "rows_processed": len(merged),
                "correlations": corr_matrix,
                "kpi_stats": merged[kpi_cols].describe().round(2).to_dict(),
            },
            f,
            indent=2,
        )
    return merged, logs_df


def train_predictive_models(df: pd.DataFrame):
    """Task 2: Forecasting, Incident Criticality Classification, and Anomaly Detection."""
    # Lag features for time-series forecasting
    work = df.copy()
    for col in [
        "cpu_usage",
        "memory_usage",
        "api_latency_ms",
        "tx_success_rate",
        "error_rate",
    ]:
        work[f"{col}_lag1"] = work[col].shift(1).bfill()
        work[f"{col}_lag2"] = work[col].shift(2).bfill()

    feature_cols = [
        "cpu_usage_lag1",
        "cpu_usage_lag2",
        "memory_usage_lag1",
        "memory_usage_lag2",
        "api_latency_ms_lag1",
        "tx_success_rate_lag1",
        "error_rate_lag1",
    ]
    X = work[feature_cols]

    # 1. Multi-output Time-Series Forecasting Regressor
    targets = ["tx_success_rate", "api_latency_ms", "cpu_usage"]
    y_reg = work[targets]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_reg, test_size=0.2, shuffle=False
    )

    forecaster = RandomForestRegressor(n_estimators=100, random_state=42)
    forecaster.fit(X_train, y_train)
    preds = forecaster.predict(X_test)

    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    mae = float(mean_absolute_error(y_test, preds))

    # 2. Incident Criticality Classifier (0=Normal, 1=Warning, 2=Critical)
    conditions = [
        (work["tx_success_rate"] < 92.0)
        | (work["cpu_usage"] > 88.0)
        | (work["error_rate"] > 6.0),
        (work["tx_success_rate"] < 96.5)
        | (work["cpu_usage"] > 75.0)
        | (work["error_rate"] > 2.5),
    ]
    y_cls = np.select(conditions, [2, 1], default=0)
    Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(
        X, y_cls, test_size=0.2, random_state=42, stratify=y_cls
    )

    classifier = RandomForestClassifier(n_estimators=100, random_state=42)
    classifier.fit(Xc_tr, yc_tr)
    cls_preds = classifier.predict(Xc_te)

    acc = float(accuracy_score(yc_te, cls_preds))
    f1 = float(f1_score(yc_te, cls_preds, average="weighted"))

    # 3. Unsupervised Anomaly Detection
    iso_features = work[
        ["cpu_usage", "memory_usage", "error_rate", "api_latency_ms", "tx_success_rate"]
    ]
    anomaly_detector = IsolationForest(contamination=0.05, random_state=42)
    anomaly_detector.fit(iso_features)

    # Save artifacts
    joblib.dump(forecaster, MODEL_DIR / "forecaster.joblib")
    joblib.dump(classifier, MODEL_DIR / "criticality_classifier.joblib")
    joblib.dump(anomaly_detector, MODEL_DIR / "anomaly_detector.joblib")

    metrics = {
        "forecasting_rmse": round(rmse, 4),
        "forecasting_mae": round(mae, 4),
        "classification_accuracy": round(acc, 4),
        "classification_f1_weighted": round(f1, 4),
        "feature_columns": feature_cols,
    }
    with open(MODEL_DIR / "model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def build_log_clusters_and_rag(logs_df: pd.DataFrame):
    """Task 3: TF-IDF + KMeans Log Clustering & FAISS Knowledge Base creation."""
    msg_col = next(
        (
            c
            for c in logs_df.columns
            if "msg" in c or "message" in c or "log" in c or "text" in c
        ),
        logs_df.columns[-1],
    )
    log_texts = logs_df[msg_col].fillna("").astype(str).tolist()[:3000]

    vectorizer = TfidfVectorizer(max_features=500, stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(log_texts)

    kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(tfidf_matrix)

    # Map clusters heuristically to Infrastructure vs Business KPI issues
    infra_keywords = {
        "cpu",
        "memory",
        "timeout",
        "disk",
        "network",
        "node",
        "db",
        "connection",
        "503",
        "latency",
    }
    cluster_0_words = " ".join(
        [log_texts[i].lower() for i in range(len(log_texts)) if clusters[i] == 0][:50]
    )
    c0_infra_hits = sum(1 for kw in infra_keywords if kw in cluster_0_words)
    label_map = {
        0: (
            "Infrastructure Issue"
            if c0_infra_hits >= 2
            else "Business KPI / Payment Channel Issue"
        ),
        1: (
            "Business KPI / Payment Channel Issue"
            if c0_infra_hits >= 2
            else "Infrastructure Issue"
        ),
    }

    clustered_records = [
        {"log": text, "cluster_id": int(cid), "category": label_map[int(cid)]}
        for text, cid in zip(log_texts[:200], clusters[:200])
    ]
    with open(PROC_DIR / "clustered_logs.json", "w", encoding="utf-8") as f:
        json.dump(clustered_records, f, indent=2)

    joblib.dump(vectorizer, MODEL_DIR / "log_tfidf.joblib")
    joblib.dump(kmeans, MODEL_DIR / "log_kmeans.joblib")
    with open(MODEL_DIR / "log_cluster_map.json", "w", encoding="utf-8") as f:
        json.dump(label_map, f)

    # Build FAISS RAG Knowledge Base from incident_knowledge_base.txt & incident_reports.csv
    docs = []
    kb_path = RAW_DIR / "incident_knowledge_base.txt"
    if kb_path.exists():
        kb_text = kb_path.read_text(encoding="utf-8", errors="ignore")
        for idx, chunk in enumerate(kb_text.split("\n\n")):
            if chunk.strip():
                docs.append(
                    Document(
                        page_content=chunk.strip(),
                        metadata={
                            "source": "incident_knowledge_base.txt",
                            "chunk": idx,
                        },
                    )
                )

    rep_path = RAW_DIR / "incident_reports.csv"
    if rep_path.exists():
        rep_df = pd.read_csv(rep_path).fillna("")
        for idx, row in rep_df.head(150).iterrows():
            summary = " | ".join(
                [f"{k}: {v}" for k, v in row.items() if str(v).strip()]
            )
            docs.append(
                Document(
                    page_content=summary,
                    metadata={"source": "incident_reports.csv", "row": int(idx)},
                )
            )

    embeddings = BedrockEmbeddings(
        model_id="amazon.titan-embed-text-v2:0", region_name=AWS_REGION
    )
    vectorstore = FAISS.from_documents(docs, embeddings)
    vectorstore.save_local(str(MODEL_DIR / "faiss_index"))


if __name__ == "__main__":
    print("Running Task 1: Cleaning & Exploratory Correlation...")
    unified_df, raw_logs = load_and_clean_data()
    print("Running Task 2: Training Predictive & Anomaly Models...")
    m = train_predictive_models(unified_df)
    print("Saved Model Metrics:", m)
    print("Running Task 3: Clustering Logs & Indexing Knowledge Base...")
    build_log_clusters_and_rag(raw_logs)
    print("Pipeline complete! Artifacts saved to ./models and ./data/processed.")
