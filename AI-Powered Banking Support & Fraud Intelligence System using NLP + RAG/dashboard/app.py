"""
Interactive Streamlit Application:
AI-Powered Banking Support & Fraud Intelligence System using NLP + RAG.
"""

from pathlib import Path
from sys import path
import json
import sqlite3
import pandas as pd
import plotly.express as px
import streamlit as st

BASE_DIR = Path(__file__).resolve().parents[1]
path.append(str(BASE_DIR / "src"))

from db_setup import DB_PATH, init_database, log_query
from nlp_models import NLPAnalyzer
from risk_model import RiskAssessor
from rag_engine import BankingRAGEngine
from action_engine import recommend_actions

MODEL_DIR = BASE_DIR / "models"
RAW_DIR = BASE_DIR / "data" / "raw"

st.set_page_config(
    page_title="Banking Support & Fraud AI (NLP + RAG)",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_engines():
    """Initialize SQLite DB (if missing) and load NLP, Risk, and FAISS RAG engines."""
    if not DB_PATH.exists():
        init_database()
    nlp = NLPAnalyzer()
    risk = RiskAssessor()
    rag = BankingRAGEngine()
    return nlp, risk, rag


nlp_engine, risk_engine, rag_engine = load_engines()

# ----------------- SIDEBAR -----------------
st.sidebar.title("🏦 Banking AI Copilot")
st.sidebar.caption("NLP + FAISS RAG + Fraud Risk Intelligence")

menu = st.sidebar.radio(
    "Navigation",
    [
        "💬 Live Support & Fraud Copilot",
        "📊 Model & RAG Evaluation",
        "🚨 Transaction Fraud Explorer",
        "📚 Policy KB & Audit Logs",
    ],
)

st.sidebar.markdown("---")
st.sidebar.subheader("🤖 Response Generator")
llm_provider = st.sidebar.selectbox(
    "LLM Mode",
    ["Offline Grounded RAG", "Google Gemini", "OpenAI"],
)
api_key = ""
if llm_provider != "Offline Grounded RAG":
    api_key = st.sidebar.text_input(f"{llm_provider} API Key", type="password")

top_k = st.sidebar.slider("FAISS Top-K Context Chunks", min_value=2, max_value=6, value=4)
st.sidebar.markdown("---")
st.sidebar.info(
    "Built with **scikit-learn**, **SentenceTransformers**, **FAISS**, **SQLite**, and **Streamlit**."
)


def _risk_badge(level: str) -> str:
    colors = {"High": "🔴 HIGH RISK", "Medium": "🟠 MEDIUM RISK", "Low": "🟢 LOW RISK"}
    return colors.get(level, level)


# ----------------- TAB 1: LIVE COPILOT -----------------
if menu == "💬 Live Support & Fraud Copilot":
    st.title("💬 AI Banking Support & Fraud Intelligence")
    st.markdown(
        "Enter a customer query to run **Intent & Sentiment NLP**, **FAISS Policy & Ticket Retrieval**, "
        "**Risk Classification**, and **Next-Best-Action Recommendations**."
    )

    sample_queries = [
        "I see a transaction of ₹10,000 I didn't make",
        "My account has been frozen due to pending KYC. How do I reactivate it?",
        "What is the minimum CIBIL score and processing time for a personal loan?",
        "My UPI payment failed but ₹4,500 was debited from my bank account",
        "I forgot my internet banking password and my account is locked",
    ]

    selected_sample = st.selectbox("Quick Test Scenarios (optional):", ["— Custom Query —"] + sample_queries)
    default_text = "" if selected_sample == "— Custom Query —" else selected_sample
    query_text = st.text_area("Customer Query", value=default_text, height=90, placeholder="Type customer message here...")

    with st.expander("💳 Optional: Attach Transaction Metadata for ML Fraud Scoring"):
        c1, c2, c3, c4 = st.columns(4)
        use_tx = c1.checkbox("Include Transaction", value=False)
        tx_amount = c2.number_input("Amount (INR)", min_value=0.0, value=10000.0, step=500.0)
        tx_type = c3.selectbox("Channel", ["UPI", "Credit Card", "Debit Card", "Net Banking", "ATM"])
        tx_hour = c4.slider("Hour of Day", 0, 23, 2)

        f1, f2, f3, f4 = st.columns(4)
        is_intl = f1.checkbox("International", value=False)
        vel_flag = f2.checkbox("Velocity Anomaly", value=True)
        geo_flag = f3.checkbox("Geo Anomaly", value=False)
        high_amt = f4.checkbox("High Amount Flag", value=True)

    if st.button("🚀 Analyze Query & Generate Response", type="primary"):
        if not query_text.strip():
            st.warning("Please enter a customer query.")
        else:
            tx_payload = None
            if use_tx:
                tx_payload = {
                    "amount_inr": tx_amount,
                    "hour_of_day": tx_hour,
                    "is_international": is_intl,
                    "velocity_flag": vel_flag,
                    "geo_anomaly_flag": geo_flag,
                    "high_amount_flag": high_amt,
                    "transaction_type": tx_type,
                    "merchant_category": "E-commerce",
                }

            with st.spinner("Running NLP, FAISS retrieval, and Risk Engine..."):
                nlp_res = nlp_engine.analyze(query_text)
                risk_res = risk_engine.assess_query_risk(query_text, nlp_res, tx_payload)
                chunks = rag_engine.retrieve(query_text, top_k=top_k)
                response_text = rag_engine.generate_response(
                    query_text, nlp_res, risk_res, chunks, provider=llm_provider, api_key=api_key
                )
                actions = recommend_actions(query_text, nlp_res, risk_res)
                avg_rel = round(sum(c["score"] for c in chunks) / len(chunks), 4) if chunks else 0.0

                log_query(
                    query_text=query_text,
                    predicted_intent=nlp_res["intent"],
                    sentiment=nlp_res["sentiment"],
                    risk_level=risk_res["risk_level"],
                    suggested_actions="; ".join(a["action"] for a in actions),
                    retrieval_score=avg_rel,
                )

            # KPI Row
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Detected Intent", nlp_res["intent"], f"{nlp_res['intent_confidence']}% conf")
            k2.metric("Sentiment / Urgency", nlp_res["sentiment"], f"Urgency: {nlp_res['urgency']}")
            k3.metric("Risk Classification", _risk_badge(risk_res["risk_level"]))
            k4.metric("FAISS Retrieval Score", f"{avg_rel:.2f}", f"Top-{len(chunks)} avg cosine")

            st.markdown("---")
            col_left, col_right = st.columns([3, 2])

            with col_left:
                st.subheader("🤖 Suggested Customer Response")
                st.success(response_text)

                st.subheader("📄 Retrieved Knowledge (FAISS)")
                for i, ch in enumerate(chunks, start=1):
                    with st.expander(f"#{i} [{ch['doc_type']}] {ch['source']} — Relevance: {ch['score']:.3f}"):
                        st.write(ch["text"])

            with col_right:
                st.subheader("⚡ Recommended Agent Actions")
                for act in actions:
                    st.markdown(
                        f"**{act['action']}** (`{act['priority']}`)\n\n"
                        f"- *Owner:* {act['owner']}\n"
                        f"- *Reason:* {act['reason']}"
                    )
                    st.divider()

                if risk_res["reasons"]:
                    st.subheader("🛡️ Risk Signals")
                    for r in risk_res["reasons"]:
                        st.write(f"• {r}")

# ----------------- TAB 2: EVALUATION METRICS -----------------
elif menu == "📊 Model & RAG Evaluation":
    st.title("📊 NLP, Fraud Risk & RAG Evaluation Metrics")

    nlp_m = json.loads((MODEL_DIR / "nlp_metrics.json").read_text())
    fraud_m = json.loads((MODEL_DIR / "fraud_risk_metrics.json").read_text())
    rag_m = json.loads((MODEL_DIR / "rag_eval_metrics.json").read_text())

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Intent Classification Acc", f"{nlp_m['intent']['accuracy']}%", f"F1: {nlp_m['intent']['f1_score']}")
    m2.metric("Fraud ML Accuracy", f"{fraud_m['accuracy']}%", f"ROC-AUC: {fraud_m['roc_auc']}")
    m3.metric("RAG QA Intent Acc", f"{rag_m['intent_accuracy_pct']}%", f"{rag_m['total_qa_pairs']} QA pairs")
    m4.metric("Avg Retrieval Relevance", f"{rag_m['avg_top1_retrieval_score']:.3f}", "Top-1 FAISS Cosine")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Intent Confusion Matrix")
        cm = nlp_m["intent"]["confusion_matrix"]
        classes = nlp_m["intent"]["classes"]
        fig_cm = px.imshow(
            cm,
            x=classes,
            y=classes,
            text_auto=True,
            color_continuous_scale="Blues",
            labels={"x": "Predicted", "y": "Actual"},
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    with c2:
        st.subheader("RAG Per-Query Retrieval & Groundedness")
        df_rag = pd.DataFrame(rag_m["details"])
        fig_rag = px.bar(
            df_rag,
            x="id",
            y="top1_retrieval_score",
            color="true_category",
            labels={"id": "QA ID", "top1_retrieval_score": "Top-1 Cosine Score"},
        )
        st.plotly_chart(fig_rag, use_container_width=True)

    st.subheader("Detailed RAG Evaluation (04_qa_pairs.json)")
    st.dataframe(pd.DataFrame(rag_m["details"]), use_container_width=True)

# ----------------- TAB 3: TRANSACTION EXPLORER -----------------
elif menu == "🚨 Transaction Fraud Explorer":
    st.title("🚨 SQLite Transaction & Fraud Explorer")
    st.caption("Queries normalized SQLite tables with indexed filtering and pagination.")

    with sqlite3.connect(DB_PATH) as conn:
        tx_types = ["All"] + [r[0] for r in conn.execute("SELECT DISTINCT transaction_type FROM transactions").fetchall()]
        f_col1, f_col2, f_col3 = st.columns(3)
        sel_type = f_col1.selectbox("Transaction Type", tx_types)
        sel_fraud = f_col2.selectbox("Fraud Label", ["All", "Fraud Only (1)", "Legitimate Only (0)"])
        page_size = 25
        page_num = f_col3.number_input("Page", min_value=1, value=1, step=1)

        where_clauses = []
        params = []
        if sel_type != "All":
            where_clauses.append("transaction_type = ?")
            params.append(sel_type)
        if sel_fraud == "Fraud Only (1)":
            where_clauses.append("fraud_label = 1")
        elif sel_fraud == "Legitimate Only (0)":
            where_clauses.append("fraud_label = 0")

        where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""
        total_rows = conn.execute(f"SELECT COUNT(*) FROM transactions {where_sql}", params).fetchone()[0]

        offset = (page_num - 1) * page_size
        df_page = pd.read_sql_query(
            f"SELECT * FROM transactions {where_sql} LIMIT ? OFFSET ?",
            conn,
            params=params + [page_size, offset],
        )

        st.write(f"Showing **{len(df_page)}** of **{total_rows}** matching transactions (Page {page_num}).")
        st.dataframe(df_page, use_container_width=True)

        summary_df = pd.read_sql_query(
            "SELECT transaction_type, COUNT(*) AS total, SUM(fraud_label) AS fraud_cases "
            "FROM transactions GROUP BY transaction_type",
            conn,
        )
        fig_tx = px.bar(summary_df, x="transaction_type", y=["total", "fraud_cases"], barmode="group")
        st.plotly_chart(fig_tx, use_container_width=True)

# ----------------- TAB 4: POLICY KB & AUDIT LOGS -----------------
else:
    st.title("📚 Banking Policy Knowledge Base & Query Audit Logs")
    policy_files = sorted(RAW_DIR.glob("*_policy.txt"))
    chosen = st.selectbox("Select Policy Document", [p.name for p in policy_files])
    st.text_area("Policy Content", value=(RAW_DIR / chosen).read_text(encoding="utf-8"), height=320)

    st.subheader("📝 Live Query Audit Logs (SQLite)")
    with sqlite3.connect(DB_PATH) as conn:
        logs_df = pd.read_sql_query("SELECT * FROM query_audit_logs ORDER BY log_id DESC LIMIT 50", conn)
    st.dataframe(logs_df, use_container_width=True)
