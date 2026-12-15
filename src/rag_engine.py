"""
Step 2 & Step 3: FAISS Vector Database + RAG Pipeline & Response Generation.
Chunks banking policy documents and past support tickets, encodes them with
SentenceTransformers (all-MiniLM-L6-v2), stores normalized embeddings in FAISS,
retrieves top-k relevant context, and generates grounded responses (offline or via LLM API).
"""

from pathlib import Path
import json
import re
import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BASE_DIR / "data" / "raw"
MODEL_DIR = BASE_DIR / "models"

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"


def _chunk_policy_text(file_path: Path, max_chars: int = 700) -> list[dict]:
    """Split a policy text file into coherent section chunks."""
    text = file_path.read_text(encoding="utf-8", errors="ignore")
    # Split on double newlines or section headers
    raw_blocks = re.split(r"\n{2,}", text.strip())
    chunks = []
    current = ""
    doc_name = file_path.stem.replace("_", " ").title()

    for block in raw_blocks:
        block = block.strip()
        if not block:
            continue
        if len(current) + len(block) + 1 <= max_chars:
            current = f"{current}\n{block}".strip()
        else:
            if current:
                chunks.append({
                    "doc_type": "Policy Document",
                    "source": doc_name,
                    "category": doc_name.split()[0],
                    "text": current,
                })
            current = block
    if current:
        chunks.append({
            "doc_type": "Policy Document",
            "source": doc_name,
            "category": doc_name.split()[0],
            "text": current,
        })
    return chunks


def build_knowledge_chunks() -> list[dict]:
    """Collect chunks from all policy files and representative past tickets."""
    chunks = []
    for txt_file in sorted(RAW_DIR.glob("*_policy.txt")):
        chunks.extend(_chunk_policy_text(txt_file))

    # Add deduplicated past support ticket patterns & resolutions
    tickets_df = pd.read_csv(RAW_DIR / "01_support_tickets.csv")
    seen_resolutions = set()
    for _, row in tickets_df.iterrows():
        key = (row["category"], str(row["resolution_text"])[:80])
        if key in seen_resolutions:
            continue
        seen_resolutions.add(key)
        chunks.append({
            "doc_type": "Past Support Ticket",
            "source": f"{row['ticket_id']} ({row['category']})",
            "category": row["category"],
            "text": (
                f"Category: {row['category']} | Risk: {row['risk_level']}\n"
                f"Customer Query: {row['query_text']}\n"
                f"Resolution: {row['resolution_text']}"
            ),
        })
    return chunks


def build_faiss_index() -> dict:
    """Encode knowledge chunks and persist FAISS IndexFlatIP + metadata."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    chunks = build_knowledge_chunks()
    texts = [c["text"] for c in chunks]

    embedder = SentenceTransformer(EMBED_MODEL_NAME)
    embeddings = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    embeddings = np.asarray(embeddings, dtype="float32")

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    faiss.write_index(index, str(MODEL_DIR / "faiss_index.bin"))
    with open(MODEL_DIR / "rag_chunks.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)

    return {"num_chunks": len(chunks), "embedding_dim": dim}


class BankingRAGEngine:
    """FAISS-backed Retrieval-Augmented Generation engine."""

    def __init__(self) -> None:
        if not (MODEL_DIR / "faiss_index.bin").exists() or not (MODEL_DIR / "rag_chunks.json").exists():
            build_faiss_index()

        self.index = faiss.read_index(str(MODEL_DIR / "faiss_index.bin"))
        with open(MODEL_DIR / "rag_chunks.json", "r", encoding="utf-8") as f:
            self.chunks = json.load(f)
        self.embedder = SentenceTransformer(EMBED_MODEL_NAME)

    def retrieve(self, query: str, top_k: int = 4) -> list[dict]:
        """Retrieve top_k most relevant policy/ticket chunks with cosine similarity scores."""
        q_emb = self.embedder.encode([query], normalize_embeddings=True, show_progress_bar=False)
        q_emb = np.asarray(q_emb, dtype="float32")
        scores, indices = self.index.search(q_emb, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            item = dict(self.chunks[idx])
            item["score"] = round(float(score), 4)
            results.append(item)
        return results

    def generate_response(
        self,
        query: str,
        nlp_result: dict,
        risk_result: dict,
        retrieved_chunks: list[dict],
        provider: str = "Offline Grounded RAG",
        api_key: str = "",
    ) -> str:
        """Generate a context-aware response grounded in retrieved banking knowledge."""
        context_block = "\n\n".join(
            f"[{c['doc_type']} - {c['source']} | Score: {c['score']}]\n{c['text']}"
            for c in retrieved_chunks
        )

        system_prompt = (
            "You are an AI Banking Support & Fraud Intelligence Assistant. "
            "Answer the customer's query accurately, empathetically, and concisely using ONLY "
            "the retrieved bank policies and past ticket resolutions below. "
            "Do not invent policies, timelines, or numbers not present in the context."
        )
        user_prompt = (
            f"Customer Query: {query}\n"
            f"Detected Intent: {nlp_result['intent']} | Sentiment: {nlp_result['sentiment']} | "
            f"Risk Level: {risk_result['risk_level']}\n\n"
            f"Retrieved Context:\n{context_block}\n\n"
            "Provide a clear, actionable response for the customer."
        )

        if provider == "Google Gemini" and api_key.strip():
            try:
                from google import genai
                client = genai.Client(api_key=api_key.strip())
                resp = client.models.generate_content(
                    model="gemini-2.5-flash",
                    contents=f"{system_prompt}\n\n{user_prompt}",
                )
                if resp.text:
                    return resp.text.strip()
            except Exception as exc:
                return f"⚠️ Gemini API fallback to Grounded RAG ({exc}):\n\n" + self._offline_grounded_response(
                    nlp_result, risk_result, retrieved_chunks
                )

        if provider == "OpenAI" and api_key.strip():
            try:
                from openai import OpenAI
                client = OpenAI(api_key=api_key.strip())
                resp = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.2,
                )
                return resp.choices[0].message.content.strip()
            except Exception as exc:
                return f"⚠️ OpenAI API fallback to Grounded RAG ({exc}):\n\n" + self._offline_grounded_response(
                    nlp_result, risk_result, retrieved_chunks
                )

        return self._offline_grounded_response(nlp_result, risk_result, retrieved_chunks)

    @staticmethod
    def _offline_grounded_response(nlp_result: dict, risk_result: dict, retrieved_chunks: list[dict]) -> str:
        """Synthesize a clean, zero-hallucination response directly from retrieved chunks."""
        intent = nlp_result["intent"]
        risk = risk_result["risk_level"]

        policy_chunks = [c for c in retrieved_chunks if c["doc_type"] == "Policy Document"]
        ticket_chunks = [c for c in retrieved_chunks if c["doc_type"] == "Past Support Ticket"]

        lines = []
        if risk == "High":
            lines.append(
                "**Immediate Priority Notice:** We treat unauthorized or suspicious activity with the highest urgency. "
                "Please follow the verified bank procedure below:"
            )
        elif intent == "KYC":
            lines.append("**KYC & Verification Guidance:** Based on our official KYC/AML policy:")
        elif intent == "Loan":
            lines.append("**Loan Support Guidance:** Based on our retail loan processing policy:")
        else:
            lines.append("**Account & Support Guidance:** Based on our official banking records:")

        if policy_chunks:
            top_policy = policy_chunks[0]
            snippet = top_policy["text"].replace("\n", " ")
            if len(snippet) > 480:
                snippet = snippet[:477].rsplit(" ", 1)[0] + "..."
            lines.append(f"\n**Policy Reference ({top_policy['source']}):**\n{snippet}")

        if ticket_chunks:
            top_ticket = ticket_chunks[0]
            res_match = re.search(r"Resolution:\s*(.+)", top_ticket["text"], re.DOTALL)
            if res_match:
                lines.append(f"\n**Standard Resolution (from {top_ticket['source']}):**\n{res_match.group(1).strip()}")

        return "\n".join(lines)


if __name__ == "__main__":
    info = build_faiss_index()
    print("FAISS Index Built:", info)
