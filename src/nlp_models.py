"""
Step 1: NLP Layer — Intent Classification & Sentiment/Urgency Analysis.
Trains scikit-learn TF-IDF + LogisticRegression pipelines on 01_support_tickets.csv
and provides real-time inference with urgency keyword augmentation.
"""

from pathlib import Path
import json
import re
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw"
MODEL_DIR = BASE_DIR / "models"

URGENCY_KEYWORDS = {
    "unauthorized", "didn't make", "did not make", "fraud", "scam", "stolen",
    "hacked", "immediately", "urgent", "emergency", "block", "deducted", "debited",
    "unknown", "suspicious", "compromised", "locked out", "freeze"
}

FRUSTRATION_KEYWORDS = {
    "frustrated", "angry", "ridiculous", "still waiting", "multiple times",
    "unacceptable", "terrible", "horrible", "useless", "delay", "failed again"
}


def train_nlp_models() -> dict:
    """Train and persist Intent and Sentiment classifiers, returning evaluation metrics."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RAW_DIR / "01_support_tickets.csv")

    X = df["query_text"].astype(str)
    y_intent = df["category"].astype(str)
    y_sentiment = df["sentiment"].astype(str)

    # 1. Intent Classification Pipeline
    X_train, X_test, yi_train, yi_test = train_test_split(
        X, y_intent, test_size=0.2, random_state=42, stratify=y_intent
    )

    intent_pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), stop_words="english", max_features=3000)),
        ("clf", LogisticRegression(max_iter=1000, C=2.0, random_state=42)),
    ])
    intent_pipeline.fit(X_train, yi_train)
    yi_pred = intent_pipeline.predict(X_test)

    intent_classes = sorted(y_intent.unique().tolist())
    intent_metrics = {
        "accuracy": round(float(accuracy_score(yi_test, yi_pred)) * 100, 2),
        "precision": round(float(precision_score(yi_test, yi_pred, average="weighted", zero_division=0)), 4),
        "recall": round(float(recall_score(yi_test, yi_pred, average="weighted", zero_division=0)), 4),
        "f1_score": round(float(f1_score(yi_test, yi_pred, average="weighted", zero_division=0)), 4),
        "classes": intent_classes,
        "confusion_matrix": confusion_matrix(yi_test, yi_pred, labels=intent_classes).tolist(),
        "train_size": len(X_train),
        "test_size": len(X_test),
    }

    # 2. Sentiment Classification Pipeline
    Xs_train, Xs_test, ys_train, ys_test = train_test_split(
        X, y_sentiment, test_size=0.2, random_state=42, stratify=y_sentiment
    )
    sentiment_pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=2500)),
        ("clf", LogisticRegression(max_iter=1000, C=1.5, random_state=42)),
    ])
    sentiment_pipeline.fit(Xs_train, ys_train)
    ys_pred = sentiment_pipeline.predict(Xs_test)

    sentiment_metrics = {
        "accuracy": round(float(accuracy_score(ys_test, ys_pred)) * 100, 2),
        "f1_score": round(float(f1_score(ys_test, ys_pred, average="weighted", zero_division=0)), 4),
    }

    # Save trained models & metrics
    joblib.dump(intent_pipeline, MODEL_DIR / "intent_classifier.joblib")
    joblib.dump(sentiment_pipeline, MODEL_DIR / "sentiment_classifier.joblib")

    metrics = {"intent": intent_metrics, "sentiment": sentiment_metrics}
    with open(MODEL_DIR / "nlp_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    return metrics


class NLPAnalyzer:
    """Loads trained NLP models and analyzes incoming customer queries."""

    def __init__(self) -> None:
        try:
            if not (MODEL_DIR / "intent_classifier.joblib").exists():
                train_nlp_models()
            self.intent_model = joblib.load(MODEL_DIR / "intent_classifier.joblib")
            self.sentiment_model = joblib.load(MODEL_DIR / "sentiment_classifier.joblib")
        except Exception:
            # Retrain automatically if scikit-learn version differs (e.g., Streamlit Cloud)
            train_nlp_models()
            self.intent_model = joblib.load(MODEL_DIR / "intent_classifier.joblib")
            self.sentiment_model = joblib.load(MODEL_DIR / "sentiment_classifier.joblib")

    def analyze(self, query_text: str) -> dict:
        """Return intent, confidence, sentiment, and urgency assessment."""
        text_clean = query_text.strip()
        text_lower = text_clean.lower()

        intent_probs = self.intent_model.predict_proba([text_clean])[0]
        classes = self.intent_model.classes_
        best_idx = int(intent_probs.argmax())
        predicted_intent = str(classes[best_idx])
        intent_confidence = round(float(intent_probs[best_idx]) * 100, 2)

        # Lexicon boost for clear fraud / access phrasing
        if any(k in text_lower for k in ("unauthorized", "didn't make", "did not make", "stolen card", "scam", "fraud")):
            if predicted_intent != "Fraud/Unauthorized":
                predicted_intent = "Fraud/Unauthorized"
                intent_confidence = max(intent_confidence, 92.0)

        ml_sentiment = str(self.sentiment_model.predict([text_clean])[0])

        # Urgency detection
        has_urgency_kw = any(kw in text_lower for kw in URGENCY_KEYWORDS)
        has_frustration_kw = any(kw in text_lower for kw in FRUSTRATION_KEYWORDS)
        has_large_amount = bool(re.search(r"(?:₹|rs\.?|inr|\$)\s*\d[\d,]*", text_lower))

        if has_urgency_kw or predicted_intent == "Fraud/Unauthorized":
            urgency = "High"
            if ml_sentiment == "Neutral":
                ml_sentiment = "Urgent"
        elif has_frustration_kw or ml_sentiment in {"Angry", "Frustrated", "Anxious"}:
            urgency = "Medium"
        else:
            urgency = "Low"

        return {
            "intent": predicted_intent,
            "intent_confidence": intent_confidence,
            "intent_probabilities": {
                str(c): round(float(p) * 100, 2) for c, p in zip(classes, intent_probs)
            },
            "sentiment": ml_sentiment,
            "urgency": urgency,
            "mentions_amount": has_large_amount,
        }


if __name__ == "__main__":
    results = train_nlp_models()
    print("NLP Models Trained:", json.dumps(results, indent=2))
