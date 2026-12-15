# AI-Powered Banking Support & Fraud Intelligence System using NLP + RAG

An end-to-end **Banking Customer Support & Fraud Intelligence** system built with **NLP**, **FAISS Vector Search (RAG)**, **Machine Learning Fraud Risk Scoring**, **SQLite**, and **Streamlit**.

---

## 📌 Problem Statement & Objectives
Banks handle thousands of daily queries involving unauthorized transactions, loan status, KYC restrictions, and account access. Manual triage is slow and fragmented across policy documents, transaction logs, and past support tickets.

This system unifies the workflow into a real-time AI copilot:
1. **NLP Layer (`src/nlp_models.py`)**: Classifies customer intent (`Fraud/Unauthorized`, `Loan`, `KYC`, `Account Access`) and detects sentiment/urgency.
2. **RAG Pipeline (`src/rag_engine.py`)**: Chunks banking policy documents + past resolved tickets, embeds them with `all-MiniLM-L6-v2`, indexes them in **FAISS (`IndexFlatIP`)**, and retrieves top-k grounded context.
3. **Response Generation**: Generates context-aware responses (100% offline Grounded RAG by default, with optional Google Gemini or OpenAI API support).
4. **Risk Classification (`src/risk_model.py`)**: Combines a **RandomForest** transaction fraud classifier (`02_transactions.csv`) with NLP urgency signals to classify risk (`High`, `Medium`, `Low`).
5. **Action Layer (`src/action_engine.py`)**: Recommends concrete banking actions (e.g., *Block Card*, *Raise Chargeback Dispute*, *Trigger V-CIP*, *Escalate to Fraud Desk*).
6. **SQLite Storage (`src/db_setup.py`)**: Normalized, indexed tables (`support_tickets`, `transactions`, `query_audit_logs`).
7. **Streamlit Dashboard (`dashboard/app.py`)**: Interactive copilot, evaluation metrics, SQL-paginated transaction explorer, and policy/audit viewer.

---

## 🚀 Setup & Execution

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Initialize SQLite DB, train NLP & Fraud models, build FAISS index, and evaluate RAG
python src/db_setup.py
python src/nlp_models.py
python src/risk_model.py
python src/rag_engine.py
python src/evaluate_rag.py

# 3. Launch Streamlit Dashboard
streamlit run dashboard/app.py
```

---

## 🗂️ Project Structure
```
AI-Powered Banking Support & Fraud Intelligence System using NLP + RAG/
├── dashboard/
│   └── app.py                 # Multi-tab Streamlit UI
├── data/
│   ├── raw/                   # Support tickets, transactions, policy .txt files, QA pairs
│   └── banking_support.db     # Normalized & indexed SQLite database
├── models/                    # Saved joblib classifiers, FAISS index, evaluation JSONs
├── src/
│   ├── db_setup.py            # SQLite schema, indexes & ingestion
│   ├── nlp_models.py          # TF-IDF + LogisticRegression Intent & Sentiment models
│   ├── risk_model.py          # RandomForest transaction fraud & query risk scorer
│   ├── rag_engine.py          # SentenceTransformer + FAISS retrieval & RAG response
│   ├── action_engine.py       # Next-best-action recommendation engine
│   └── evaluate_rag.py        # Benchmark on 04_qa_pairs.json
├── requirements.txt
└── README.md
```
