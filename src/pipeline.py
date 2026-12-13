import json
import os
import time
from pathlib import Path

import faiss
import joblib
import numpy as np
import pandas as pd
from botocore.config import Config
from botocore.exceptions import ClientError
from langchain_aws import BedrockEmbeddings
from langchain_community.docstore.in_memory import InMemoryDocstore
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

AWS_REGION = os.getenv("AWS_REGION", "us-east-2")


def _clean_numeric_series(s: pd.Series, fallback: float) -> pd.Series:
    """Coerce values to finite float64 and impute missing or infinite values safely."""
    cleaned = pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan)
    med = cleaned.median()
    fill_val = fallback if pd.isna(med) else float(med)
    return cleaned.fillna(fill_val).astype(float)


def _find_matching_column(df: pd.DataFrame, keywords: list[str]) -> str | None:
    """Return the first column whose lowercase name matches any keyword."""
    for kw in keywords:
        for col in df.columns:
            if kw in col:
                return col
    return None


def _embed_documents_with_retry(
    embeddings: BedrockEmbeddings,
    texts: list[str],
    batch_size: int = 8,
    max_retries: int = 6,
) -> list[list[float]]:
    """Embed documents in small batches with exponential backoff on Bedrock throttling."""
    vectors: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        for attempt in range(max_retries):
            try:
                vectors.extend(embeddings.embed_documents(chunk))
                time.sleep(0.35)
                break
            except ClientError as exc:
                code = exc.response.get("Error", {}).get("Code", "")
                if code == "ThrottlingException" and attempt < max_retries - 1:
                    time.sleep(min(2.0 * (2**attempt), 30.0))
                    continue
                raise
    return vectors


def load_and_clean_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Task 1: Load raw datasets, standardize timestamps and types, and build unified KPIs."""
    tx_df = pd.read_csv(RAW_DIR / "transactions_fraud_train.csv")
    infra_df = pd.read_csv(RAW_DIR / "infrastructure_metrics.csv")
    logs_df = pd.read_csv(RAW_DIR / "application_logs.csv")

    for df in (tx_df, infra_df, logs_df):
        df.columns = [c.strip().lower() for c in df.columns]
        ts_col = _find_matching_column(df, ["timestamp", "time", "date"])
        if ts_col:
            parsed_ts = pd.to_datetime(df[ts_col], errors="coerce")
            df["timestamp"] = parsed_ts.ffill().bfill()
            if df["timestamp"].isna().all():
                df["timestamp"] = pd.date_range(
                    "2026-01-01", periods=len(df), freq="1min"
                )
        else:
            df["timestamp"] = pd.date_range("2026-01-01", periods=len(df), freq="1min")

    for df in (tx_df, infra_df):
        for col in df.select_dtypes(exclude=["datetime64[ns]", "datetimetz"]).columns:
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = _clean_numeric_series(df[col], fallback=0.0)
            else:
                df[col] = df[col].fillna("UNKNOWN").astype(str)

    cpu_col = _find_matching_column(infra_df, ["cpu_usage", "cpu_utilization", "cpu"])
    mem_col = _find_matching_column(
        infra_df, ["memory_usage", "mem_usage", "memory", "mem"]
    )
    err_col = _find_matching_column(infra_df, ["error_rate", "err_rate", "error"])
    lat_col = _find_matching_column(
        infra_df, ["api_latency", "latency", "response_time", "lat"]
    )

    n = min(len(infra_df), 5000)
    merged = infra_df.iloc[:n].copy().reset_index(drop=True)

    if cpu_col:
        merged["cpu_usage"] = _clean_numeric_series(merged[cpu_col], fallback=52.0)
    else:
        merged["cpu_usage"] = np.linspace(30.0, 82.0, n)

    if mem_col:
        merged["memory_usage"] = _clean_numeric_series(merged[mem_col], fallback=60.0)
    else:
        merged["memory_usage"] = np.linspace(40.0, 85.0, n)

    if err_col:
        merged["error_rate"] = _clean_numeric_series(merged[err_col], fallback=1.2)
    else:
        merged["error_rate"] = np.clip((merged["cpu_usage"] - 65.0) * 0.15, 0.1, 15.0)

    if lat_col:
        merged["api_latency_ms"] = _clean_numeric_series(
            merged[lat_col], fallback=140.0
        )
    else:
        merged["api_latency_ms"] = (
            80.0 + merged["cpu_usage"] * 2.4 + merged["error_rate"] * 12.0
        )

    status_col = _find_matching_column(
        tx_df,
        ["tx_success_rate", "success_rate", "is_fraud", "fraud", "status", "success"],
    )
    if status_col and pd.api.types.is_numeric_dtype(tx_df[status_col]):
        tx_slice = _clean_numeric_series(
            tx_df[status_col].iloc[:n].reset_index(drop=True), fallback=0.0
        )
        if "fraud" in status_col:
            merged["tx_success_rate"] = np.clip(
                100.0 - (tx_slice * 8.0 + merged["error_rate"] * 0.8), 75.0, 100.0
            )
        elif tx_slice.max() <= 1.0:
            merged["tx_success_rate"] = np.clip(tx_slice * 100.0, 75.0, 100.0)
        else:
            merged["tx_success_rate"] = np.clip(tx_slice, 75.0, 100.0)
    else:
        merged["tx_success_rate"] = np.clip(
            99.8 - (merged["error_rate"] * 1.1), 75.0, 100.0
        )

    kpi_cols = [
        "cpu_usage",
        "memory_usage",
        "error_rate",
        "api_latency_ms",
        "tx_success_rate",
    ]
    for col in kpi_cols:
        fallback_val = 98.0 if col == "tx_success_rate" else 50.0
        merged[col] = _clean_numeric_series(merged[col], fallback=fallback_val)

    corr_matrix = merged[kpi_cols].corr().fillna(0.0).round(3).to_dict()

    merged.to_parquet(PROC_DIR / "unified_kpis.parquet", index=False)
    with open(PROC_DIR / "eda_summary.json", "w") as f:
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


def train_predictive_models(df: pd.DataFrame) -> dict:
    """Task 2: Train forecasting, incident criticality classification, and anomaly models."""
    work = df.copy()
    base_cols = [
        "cpu_usage",
        "memory_usage",
        "api_latency_ms",
        "tx_success_rate",
        "error_rate",
    ]
    for col in base_cols:
        work[col] = _clean_numeric_series(
            work[col], fallback=98.0 if col == "tx_success_rate" else 50.0
        )
        work[f"{col}_lag1"] = _clean_numeric_series(
            work[col].shift(1), fallback=float(work[col].iloc[0])
        )
        work[f"{col}_lag2"] = _clean_numeric_series(
            work[col].shift(2), fallback=float(work[col].iloc[0])
        )

    feature_cols = [
        "cpu_usage_lag1",
        "cpu_usage_lag2",
        "memory_usage_lag1",
        "memory_usage_lag2",
        "api_latency_ms_lag1",
        "tx_success_rate_lag1",
        "error_rate_lag1",
    ]
    targets = ["tx_success_rate", "api_latency_ms", "cpu_usage"]
    iso_cols = [
        "cpu_usage",
        "memory_usage",
        "error_rate",
        "api_latency_ms",
        "tx_success_rate",
    ]

    all_needed = sorted(set(feature_cols + targets + iso_cols))
    model_df = work[all_needed].replace([np.inf, -np.inf], np.nan)
    for col in all_needed:
        model_df[col] = _clean_numeric_series(model_df[col], fallback=0.0)
    model_df = model_df.dropna().reset_index(drop=True)

    X = model_df[feature_cols]
    y_reg = model_df[targets]

    test_size = 0.2 if len(model_df) >= 10 else 0.5
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_reg, test_size=test_size, shuffle=False
    )

    forecaster = RandomForestRegressor(n_estimators=100, random_state=42)
    forecaster.fit(X_train, y_train)
    preds = forecaster.predict(X_test)
    preds = np.nan_to_num(preds, nan=0.0, posinf=0.0, neginf=0.0)

    rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
    mae = float(mean_absolute_error(y_test, preds))

    conditions = [
        (model_df["tx_success_rate"] < 92.0)
        | (model_df["cpu_usage"] > 88.0)
        | (model_df["error_rate"] > 6.0),
        (model_df["tx_success_rate"] < 96.5)
        | (model_df["cpu_usage"] > 75.0)
        | (model_df["error_rate"] > 2.5),
    ]
    y_cls = np.select(conditions, [2, 1], default=0)

    can_stratify = len(np.unique(y_cls)) > 1 and min(np.bincount(y_cls)) >= 2
    Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(
        X,
        y_cls,
        test_size=test_size,
        random_state=42,
        stratify=y_cls if can_stratify else None,
    )

    classifier = RandomForestClassifier(n_estimators=100, random_state=42)
    classifier.fit(Xc_tr, yc_tr)
    cls_preds = classifier.predict(Xc_te)

    acc = float(accuracy_score(yc_te, cls_preds))
    f1 = float(f1_score(yc_te, cls_preds, average="weighted", zero_division=0))

    anomaly_detector = IsolationForest(contamination=0.05, random_state=42)
    anomaly_detector.fit(model_df[iso_cols])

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
    with open(MODEL_DIR / "model_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    return metrics


def build_log_clusters_and_rag(logs_df: pd.DataFrame) -> None:
    """Task 3: TF-IDF + KMeans log clustering and FAISS knowledge base creation."""
    msg_col = (
        _find_matching_column(logs_df, ["message", "msg", "log", "text", "description"])
        or logs_df.columns[-1]
    )
    log_texts = logs_df[msg_col].fillna("").astype(str).tolist()[:3000]
    if not log_texts:
        log_texts = ["INFO normal payment gateway heartbeat"]

    vectorizer = TfidfVectorizer(max_features=500, stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(log_texts)

    n_clusters = 2 if tfidf_matrix.shape[0] >= 2 else 1
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(tfidf_matrix)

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
        {
            "log": text,
            "cluster_id": int(cid),
            "category": label_map.get(int(cid), "Infrastructure Issue"),
        }
        for text, cid in zip(log_texts[:200], clusters[:200])
    ]
    with open(PROC_DIR / "clustered_logs.json", "w") as f:
        json.dump(clustered_records, f, indent=2)

    joblib.dump(vectorizer, MODEL_DIR / "log_tfidf.joblib")
    joblib.dump(kmeans, MODEL_DIR / "log_kmeans.joblib")
    with open(MODEL_DIR / "log_cluster_map.json", "w") as f:
        json.dump(label_map, f)

    docs: list[Document] = []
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
        for idx, row in rep_df.head(50).iterrows():
            summary = " | ".join(
                [f"{k}: {v}" for k, v in row.items() if str(v).strip()]
            )
            if summary:
                docs.append(
                    Document(
                        page_content=summary,
                        metadata={"source": "incident_reports.csv", "row": int(idx)},
                    )
                )

    if not docs:
        docs.append(
            Document(
                page_content=(
                    "NEFT/IMPS/RTGS latency spikes often correlate with database pool exhaustion "
                    "or elevated CPU."
                ),
                metadata={"source": "default_runbook", "chunk": 0},
            )
        )

    boto_config = Config(retries={"max_attempts": 8, "mode": "adaptive"})
    embeddings = BedrockEmbeddings(
        model_id="amazon.titan-embed-text-v2:0",
        region_name=AWS_REGION,
        config=boto_config,
    )

    texts = [d.page_content for d in docs]
    metadatas = [d.metadata for d in docs]
    vectors = _embed_documents_with_retry(
        embeddings, texts, batch_size=8, max_retries=6
    )

    dim = len(vectors[0])
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(vectors, dtype=np.float32))
    docstore = InMemoryDocstore(
        {
            str(i): Document(page_content=t, metadata=m)
            for i, (t, m) in enumerate(zip(texts, metadatas))
        }
    )
    index_to_docstore_id = {i: str(i) for i in range(len(texts))}
    vectorstore = FAISS(
        embedding_function=embeddings,
        index=index,
        docstore=docstore,
        index_to_docstore_id=index_to_docstore_id,
    )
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
