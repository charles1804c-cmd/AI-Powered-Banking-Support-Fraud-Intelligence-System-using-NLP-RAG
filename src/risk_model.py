"""
Step 4: Risk Classification & Transaction Fraud ML Model.
Trains a RandomForestClassifier on 02_transactions.csv (2,000 transactions)
and combines ML transaction fraud probability with NLP intent/urgency for real-time risk scoring.
"""

from pathlib import Path
import json
import re
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw"
MODEL_DIR = BASE_DIR / "models"


def _prepare_tx_features(df: pd.DataFrame) -> pd.DataFrame:
    """Convert Yes/No flags and select structured features for fraud modeling."""
    data = df.copy()
    for col in ["is_international", "velocity_flag", "geo_anomaly_flag", "high_amount_flag"]:
        data[col] = data[col].map({"Yes": 1, "No": 0}).fillna(0).astype(int)

    feature_cols = [
        "amount_inr",
        "hour_of_day",
        "is_international",
        "velocity_flag",
        "geo_anomaly_flag",
        "high_amount_flag",
        "transaction_type",
        "merchant_category",
    ]
    return data[feature_cols]


def train_fraud_risk_model() -> dict:
    """Train and persist transaction fraud classifier on 02_transactions.csv."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RAW_DIR / "02_transactions.csv")

    X = _prepare_tx_features(df)
    y = df["fraud_label"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    numeric_features = [
        "amount_inr", "hour_of_day", "is_international",
        "velocity_flag", "geo_anomaly_flag", "high_amount_flag"
    ]
    categorical_features = ["transaction_type", "merchant_category"]

    preprocessor = ColumnTransformer([
        ("num", "passthrough", numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ])

    clf = Pipeline([
        ("prep", preprocessor),
        ("rf", RandomForestClassifier(
            n_estimators=150,
            max_depth=10,
            class_weight="balanced",
            random_state=42,
        )),
    ])

    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)) * 100, 2),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "fraud_rate_pct": round(float(y.mean()) * 100, 2),
    }

    joblib.dump(clf, MODEL_DIR / "fraud_risk_classifier.joblib")
    with open(MODEL_DIR / "fraud_risk_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    return metrics


class RiskAssessor:
    """Combines NLP signals and optional transaction metadata to output High/Medium/Low risk."""

    def __init__(self) -> None:
        try:
            if not (MODEL_DIR / "fraud_risk_classifier.joblib").exists():
                train_fraud_risk_model()
            self.tx_model = joblib.load(MODEL_DIR / "fraud_risk_classifier.joblib")
        except Exception:
            # Retrain automatically if scikit-learn version differs (e.g., Streamlit Cloud)
            train_fraud_risk_model()
            self.tx_model = joblib.load(MODEL_DIR / "fraud_risk_classifier.joblib")

    def score_transaction(self, tx_dict: dict) -> float:
        """Return probability (0-1) that a transaction is fraudulent."""
        row = pd.DataFrame([{
            "amount_inr": float(tx_dict.get("amount_inr", 0.0)),
            "hour_of_day": int(tx_dict.get("hour_of_day", 12)),
            "is_international": 1 if tx_dict.get("is_international") in (True, "Yes", 1) else 0,
            "velocity_flag": 1 if tx_dict.get("velocity_flag") in (True, "Yes", 1) else 0,
            "geo_anomaly_flag": 1 if tx_dict.get("geo_anomaly_flag") in (True, "Yes", 1) else 0,
            "high_amount_flag": 1 if tx_dict.get("high_amount_flag") in (True, "Yes", 1) else 0,
            "transaction_type": str(tx_dict.get("transaction_type", "UPI")),
            "merchant_category": str(tx_dict.get("merchant_category", "E-commerce")),
        }])
        return float(self.tx_model.predict_proba(row)[0, 1])

    def assess_query_risk(self, query_text: str, nlp_result: dict, tx_dict: dict = None) -> dict:
        """
        Classify overall risk level:
        - High -> Fraud / Unauthorized / High-risk transaction
        - Medium -> Sensitive (KYC restriction, Account lockout, Urgent Loan dispute)
        - Low -> General inquiry
        """
        intent = nlp_result["intent"]
        urgency = nlp_result["urgency"]
        text_lower = query_text.lower()

        tx_fraud_prob = self.score_transaction(tx_dict) if tx_dict else None

        # Extract numeric amount if mentioned in query
        amt_match = re.search(r"(?:₹|rs\.?|inr)\s*([\d,]+)", text_lower)
        mentioned_amt = float(amt_match.group(1).replace(",", "")) if amt_match else 0.0

        reasons = []
        if intent == "Fraud/Unauthorized" or (tx_fraud_prob is not None and tx_fraud_prob >= 0.6):
            risk_level = "High"
            reasons.append("Unauthorized / Fraudulent activity detected")
            if mentioned_amt >= 5000:
                reasons.append(f"High disputed amount (₹{mentioned_amt:,.0f})")
            if tx_fraud_prob is not None and tx_fraud_prob >= 0.6:
                reasons.append(f"Transaction ML fraud score: {tx_fraud_prob*100:.1f}%")
        elif intent in {"KYC", "Account Access"} and (
            urgency in {"High", "Medium"} or any(w in text_lower for w in ("freeze", "frozen", "locked", "blocked", "hacked", "suspended"))
        ):
            risk_level = "Medium"
            reasons.append(f"Sensitive {intent} / account restriction issue")
        elif intent == "Loan" and urgency == "High":
            risk_level = "Medium"
            reasons.append("Urgent loan / EMI discrepancy")
        elif tx_fraud_prob is not None and tx_fraud_prob >= 0.35:
            risk_level = "Medium"
            reasons.append(f"Moderate transaction anomaly ({tx_fraud_prob*100:.1f}%)")
        else:
            risk_level = "Low"
            reasons.append("Standard informational or routine support query")

        return {
            "risk_level": risk_level,
            "tx_fraud_probability": round(tx_fraud_prob * 100, 2) if tx_fraud_prob is not None else None,
            "reasons": reasons,
        }


if __name__ == "__main__":
    stats = train_fraud_risk_model()
    print("Fraud Risk Model Trained:", json.dumps(stats, indent=2))
