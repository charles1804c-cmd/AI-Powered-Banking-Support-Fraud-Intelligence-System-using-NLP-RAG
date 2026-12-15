"""
SQL Database Setup & Ingestion (SQLite).
Implements normalized tables with proper indexes as specified in the project guidelines:
1. support_tickets (from 01_support_tickets.csv)
2. transactions (from 02_transactions.csv)
3. query_audit_logs (stores live user queries, predicted intent, risk level, and actions)
"""

from pathlib import Path
import sqlite3
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw"
DB_PATH = BASE_DIR / "data" / "banking_support.db"


def create_schema(conn: sqlite3.Connection) -> None:
    """Create normalized tables and indexes for fast querying."""
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS support_tickets (
            ticket_id TEXT PRIMARY KEY,
            date_created TEXT NOT NULL,
            customer_id TEXT NOT NULL,
            channel TEXT NOT NULL,
            category TEXT NOT NULL,
            sub_category TEXT,
            query_text TEXT NOT NULL,
            sentiment TEXT,
            risk_level TEXT NOT NULL,
            resolution_text TEXT,
            resolution_time_minutes INTEGER,
            resolved_by TEXT,
            customer_satisfaction INTEGER,
            escalated TEXT
        );
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS transactions (
            transaction_id TEXT PRIMARY KEY,
            account_id TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            amount_inr REAL NOT NULL,
            merchant_name TEXT,
            merchant_category TEXT,
            transaction_type TEXT,
            city TEXT,
            hour_of_day INTEGER,
            day_of_week TEXT,
            is_international TEXT,
            velocity_flag TEXT,
            geo_anomaly_flag TEXT,
            high_amount_flag TEXT,
            fraud_label INTEGER NOT NULL,
            fraud_reason TEXT
        );
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS query_audit_logs (
            log_id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            query_text TEXT NOT NULL,
            predicted_intent TEXT NOT NULL,
            sentiment TEXT NOT NULL,
            risk_level TEXT NOT NULL,
            suggested_actions TEXT NOT NULL,
            retrieval_score REAL
        );
    """)

    # Indexes for query performance optimization
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_tickets_category ON support_tickets(category);")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_tickets_risk ON support_tickets(risk_level);")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_tx_account ON transactions(account_id);")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_tx_fraud ON transactions(fraud_label);")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_tx_type ON transactions(transaction_type);")

    conn.commit()


def ingest_data(conn: sqlite3.Connection) -> dict:
    """Load CSV datasets into SQLite tables with error handling."""
    tickets_df = pd.read_csv(RAW_DIR / "01_support_tickets.csv")
    tx_df = pd.read_csv(RAW_DIR / "02_transactions.csv")

    tickets_df.to_sql("support_tickets", conn, if_exists="replace", index=False)
    tx_df.to_sql("transactions", conn, if_exists="replace", index=False)

    # Re-apply indexes after replace
    create_schema(conn)
    return {
        "support_tickets_rows": len(tickets_df),
        "transactions_rows": len(tx_df),
    }


def log_query(
    query_text: str,
    predicted_intent: str,
    sentiment: str,
    risk_level: str,
    suggested_actions: str,
    retrieval_score: float,
) -> None:
    """Insert a live query evaluation record into query_audit_logs."""
    try:
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute(
                """
                INSERT INTO query_audit_logs
                (query_text, predicted_intent, sentiment, risk_level, suggested_actions, retrieval_score)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (query_text, predicted_intent, sentiment, risk_level, suggested_actions, retrieval_score),
            )
            conn.commit()
    except sqlite3.Error as exc:
        print(f"SQLite logging error: {exc}")


def init_database() -> dict:
    """Initialize SQLite schema and ingest raw datasets."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        create_schema(conn)
        counts = ingest_data(conn)
    return counts


if __name__ == "__main__":
    stats = init_database()
    print(f"Database initialized at {DB_PATH}: {stats}")
