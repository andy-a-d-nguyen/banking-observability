import os
from typing import List, TypedDict

from langchain_aws import BedrockEmbeddings, ChatBedrockConverse
from langchain_community.vectorstores import FAISS
from langgraph.graph import END, START, StateGraph

AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
ERGO_MODEL_ID = os.getenv("ERGO_MODEL_ID", "us.amazon.ergo-1.0")


class IncidentState(TypedDict):
    query: str
    live_context: str
    retrieved_docs: list[str]
    rca_report: str


def _get_retriever():
    embeddings = BedrockEmbeddings(
        model_id="amazon.titan-embed-text-v2:0",
        region_name=AWS_REGION,
    )
    vs = FAISS.load_local(
        "models/faiss_index",
        embeddings,
        allow_dangerous_deserialization=True,
    )
    return vs.as_retriever(search_kwargs={"k": 4})


def retrieve_kb_node(state: IncidentState) -> IncidentState:
    retriever = _get_retriever()
    docs = retriever.invoke(state["query"])
    formatted = [f"[{d.metadata.get('source', 'KB')}] {d.page_content}" for d in docs]
    return {**state, "retrieved_docs": formatted}


def synthesize_rca_node(state: IncidentState) -> IncidentState:
    llm = ChatBedrockConverse(
        model=ERGO_MODEL_ID,
        region_name=AWS_REGION,
        temperature=0.2,
        max_tokens=8192,  # Recommended minimum for Amazon Ergo reasoning + final answer
    )

    kb_context = (
        "\n\n".join(state["retrieved_docs"]) or "No historical runbooks matched."
    )
    prompt = f"""You are an AI Site Reliability & Digital Banking Operations Architect.
Analyze the live telemetry, clustered logs, and historical runbooks below to provide a concise, actionable Root Cause Analysis (RCA).

### Live Telemetry & Log Summary
{state['live_context']}

### Retrieved Historical Incidents & Runbooks
{kb_context}

### Operator Question / Incident Prompt
{state['query']}

Provide your response structured into:
1. **Probable Root Cause** (linking infrastructure load to NEFT/IMPS/RTGS business KPI impact)
2. **Evidence from Logs & Runbooks**
3. **Immediate Remediation Steps**
4. **Preventive Recommendation**"""

    response = llm.invoke([("user", prompt)])

    # Extract clean text content (handling structured content blocks if reasoning blocks are returned)
    if isinstance(response.content, list):
        text_parts = [
            b["text"]
            for b in response.content
            if isinstance(b, dict) and b.get("type") == "text"
        ]
        final_text = "\n".join(text_parts)
    else:
        final_text = str(response.content)

    return {**state, "rca_report": final_text}


def build_rca_graph():
    workflow = StateGraph(IncidentState)
    workflow.add_node("retrieve_kb", retrieve_kb_node)
    workflow.add_node("synthesize_rca", synthesize_rca_node)

    workflow.add_edge(START, "retrieve_kb")
    workflow.add_edge("retrieve_kb", "synthesize_rca")
    workflow.add_edge("synthesize_rca", END)
    return workflow.compile()


rca_agent = build_rca_graph()
