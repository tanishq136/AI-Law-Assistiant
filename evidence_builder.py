"""
evidence_builder.py

Builds a structured, LLM-safe evidence pack
from legal-aware FAISS retrieval results.

NO retrieval
NO embeddings
NO generation
"""

from typing import List, Dict
from collections import Counter


# ---------------- CONFIG ----------------
MAX_EVIDENCE = 5
MIN_LEGAL_SCORE = 2


# ---------------- NORMALIZATION ----------------
def normalize_text(text: str) -> str:
    """
    Light cleanup for LLM consumption.
    Do NOT paraphrase or summarize.
    """
    text = text.replace("\n", " ")
    text = " ".join(text.split())
    return text.strip()


# ---------------- ACT FILTER ----------------
def matches_intent_act(chunk_acts: List[str], intent_act: str) -> bool:
    """
    Ensures retrieved evidence matches the queried Act.
    If no intent act, allow all.
    """
    if not intent_act:
        return True

    chunk_acts = [a.lower() for a in chunk_acts]
    return intent_act.lower() in chunk_acts


# ---------------- PRIMARY SECTION DETECTION ----------------
def detect_primary_section(evidence: List[Dict]) -> str | None:
    """
    Determines the most legally relevant section
    using frequency + legal_score weighting.
    """
    counter = Counter()

    for ev in evidence:
        for sec in ev.get("sections", []):
            counter[sec] += ev.get("legal_score", 1)

    if not counter:
        return None

    return counter.most_common(1)[0][0]


# ---------------- EVIDENCE BUILDER ----------------
def build_evidence_pack(
    query: str,
    intent: Dict,
    retrieved_chunks: List[Dict]
) -> Dict:
    """
    Converts retriever output into a structured evidence pack.
    """

    evidence = []

    for idx, chunk in enumerate(retrieved_chunks, start=1):

        # Skip weak legal signals
        if chunk.get("legal_score", 0) < MIN_LEGAL_SCORE:
            continue

        # 🚫 Act mismatch filtering (CRITICAL FIX)
        if not matches_intent_act(chunk.get("acts", []), intent.get("act")):
            continue

        evidence.append({
            "id": idx,
            "legal_score": chunk["legal_score"],
            "source": chunk.get("source", "faiss_index"),

            # 🔑 Legal metadata
            "acts": chunk.get("acts", []),
            "sections": chunk.get("sections", []),
            "citations": chunk.get("citations", []),

            # Raw legal text
            "text": normalize_text(chunk["text"])
        })

        if len(evidence) >= MAX_EVIDENCE:
            break

    status = "sufficient" if evidence else "insufficient"

    # 🧠 Identify main answering provision
    primary_section = detect_primary_section(evidence)

    return {
        "query": query,
        "intent": intent,
        "primary_section": primary_section,
        "evidence_status": status,
        "evidence_count": len(evidence),
        "evidence": evidence
    }


# ---------------- SAFETY CHECK ----------------
def is_answerable(evidence_pack: Dict) -> bool:
    """
    Decides whether LLM should attempt an answer.
    """

    if evidence_pack["evidence_status"] != "sufficient":
        return False

    if evidence_pack["evidence_count"] < 1:
        return False

    if not evidence_pack.get("primary_section"):
        return False

    return True
