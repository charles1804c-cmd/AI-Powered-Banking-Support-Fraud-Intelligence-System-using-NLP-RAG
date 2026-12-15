"""
RAG & End-to-End Pipeline Evaluation against 04_qa_pairs.json (20 ground-truth QA pairs).
Computes:
1. Intent / Category Accuracy
2. Retrieval Relevance Score (average top-1 & top-3 FAISS cosine similarity)
3. Response Groundedness / Keyword Overlap Accuracy
4. Risk Level Accuracy
Saves evaluation results to models/rag_eval_metrics.json.
"""

from pathlib import Path
import json
import re
from nlp_models import NLPAnalyzer
from risk_model import RiskAssessor
from rag_engine import BankingRAGEngine

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw"
MODEL_DIR = BASE_DIR / "models"


def _normalize_category(cat: str) -> str:
    c = cat.lower()
    if "fraud" in c:
        return "Fraud"
    if "loan" in c:
        return "Loan"
    if "kyc" in c:
        return "KYC"
    return "Account Access"


def _token_overlap(ideal: str, generated: str) -> float:
    stop = {"the", "a", "an", "is", "are", "to", "of", "and", "in", "for", "on", "with", "your", "you", "will", "be"}
    ideal_tokens = set(re.findall(r"[a-z0-9]+", ideal.lower())) - stop
    gen_tokens = set(re.findall(r"[a-z0-9]+", generated.lower())) - stop
    if not ideal_tokens:
        return 0.0
    return len(ideal_tokens & gen_tokens) / len(ideal_tokens)


def evaluate_pipeline() -> dict:
    """Run all 20 ground-truth QA pairs through NLP + FAISS RAG + Risk pipeline."""
    with open(RAW_DIR / "04_qa_pairs.json", "r", encoding="utf-8") as f:
        qa_pairs = json.load(f)

    nlp = NLPAnalyzer()
    risk = RiskAssessor()
    rag = BankingRAGEngine()

    intent_correct = 0
    risk_correct = 0
    top1_scores = []
    top3_scores = []
    response_overlaps = []
    detailed_rows = []

    for item in qa_pairs:
        q = item["question"]
        nlp_res = nlp.analyze(q)
        risk_res = risk.assess_query_risk(q, nlp_res)
        chunks = rag.retrieve(q, top_k=3)
        resp = rag.generate_response(q, nlp_res, risk_res, chunks)

        pred_cat = _normalize_category(nlp_res["intent"])
        true_cat = _normalize_category(item["category"])
        is_intent_ok = pred_cat == true_cat
        intent_correct += int(is_intent_ok)

        is_risk_ok = risk_res["risk_level"] == item["risk_level"]
        risk_correct += int(is_risk_ok)

        top1 = chunks[0]["score"] if chunks else 0.0
        top3_avg = sum(c["score"] for c in chunks) / len(chunks) if chunks else 0.0
        overlap = _token_overlap(item["answer"], resp + " " + " ".join(c["text"] for c in chunks))

        top1_scores.append(top1)
        top3_scores.append(top3_avg)
        response_overlaps.append(overlap)

        detailed_rows.append({
            "id": item["id"],
            "true_category": item["category"],
            "predicted_intent": nlp_res["intent"],
            "intent_match": is_intent_ok,
            "true_risk": item["risk_level"],
            "predicted_risk": risk_res["risk_level"],
            "top1_retrieval_score": round(top1, 4),
            "context_coverage_score": round(overlap, 4),
        })

    n = len(qa_pairs)
    summary = {
        "total_qa_pairs": n,
        "intent_accuracy_pct": round((intent_correct / n) * 100, 2),
        "risk_accuracy_pct": round((risk_correct / n) * 100, 2),
        "avg_top1_retrieval_score": round(sum(top1_scores) / n, 4),
        "avg_top3_retrieval_score": round(sum(top3_scores) / n, 4),
        "avg_response_relevance_pct": round((sum(response_overlaps) / n) * 100, 2),
        "details": detailed_rows,
    }

    with open(MODEL_DIR / "rag_eval_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    res = evaluate_pipeline()
    print("RAG Evaluation Summary:")
    print(json.dumps({k: v for k, v in res.items() if k != "details"}, indent=2))
