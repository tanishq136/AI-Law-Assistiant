"""
legal_aware_retrieval.py

Legal-aware FAISS retriever for LawAid.

Responsibilities:
- Encode user query
- Retrieve high-recall candidates from FAISS
- Apply legal-aware scoring
- Extract explicit legal metadata (acts, sections, citations)
- Return structured chunks for evidence_builder

NO LLM usage
NO generation
"""

import os
import re
import pickle
import faiss # type: ignore
from typing import Dict, List
from sentence_transformers import SentenceTransformer


# ---------------- CPU SAFETY ----------------
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"


# ---------------- CONFIG ----------------
INDEX_PATH = "legal_index.faiss"
META_PATH = "metadata.pkl"

TOP_K_FAISS = 30        # high recall
FINAL_TOP_K = 5         # high precision
MIN_CHUNK_WORDS = 80


# ---------------- MODEL ----------------
print("🔄 Loading embedding model (query-side only)...")
model = SentenceTransformer("all-MiniLM-L6-v2")


# ---------------- LEGAL PATTERNS ----------------
SECTION_PATTERN = re.compile(
    r'\b(?:section|sec\.?)\s?(\d+[A-Za-z]?)\b',
    re.I
)

ACT_PATTERN = re.compile(
    r'\b(IPC|CrPC|CPC|Constitution|Evidence Act|IT Act|NDPS Act)\b',
    re.I
)

CASE_PATTERN = re.compile(
    r'\bAIR\s?\d{4}.*?\d+|\(\d{4}\)\s?\d+\s?SCC\b',
    re.I
)


# ---------------- LOAD INDEX & METADATA ----------------
print("🔄 Loading FAISS index...")
index = faiss.read_index(INDEX_PATH)

print("🔄 Loading metadata...")
with open(META_PATH, "rb") as f:
    metadata = pickle.load(f)

assert isinstance(metadata, list), "❌ Metadata must be a list"
assert "text" in metadata[0], "❌ Each metadata item must contain 'text'"


# ---------------- INTENT EXTRACTION ----------------
def extract_legal_intent(query: str) -> Dict:
    """
    Extracts legal intent from user query.
    """
    intent = {
        "act": None,
        "sections": []
    }

    act_match = ACT_PATTERN.search(query)
    if act_match:
        intent["act"] = act_match.group(0).lower()

    intent["sections"] = re.findall(
        r'(?:section|sec\.?)\s?(\d+[A-Za-z]?)',
        query,
        re.I
    )

    return intent


# ---------------- CHUNK METADATA EXTRACTION ----------------
def extract_chunk_metadata(text: str) -> Dict:
    """
    Extracts explicit legal metadata from a text chunk.
    """

    acts = list(set(
        m.group(0).lower() for m in ACT_PATTERN.finditer(text)
    ))

    sections = list(set(
        re.findall(r'(?:section|sec\.?)\s?(\d+[A-Za-z]?)', text, re.I)
    ))

    citations = list(set(
        m.group(0) for m in CASE_PATTERN.finditer(text)
    ))

    return {
        "acts": acts,
        "sections": sections,
        "citations": citations
    }


# ---------------- LEGAL SCORING ----------------
def compute_legal_score(text: str, intent: Dict) -> int:
    """
    Computes deterministic legal relevance score.

    Scoring logic:
    +3  section present
    +3  act present
    +2  case citation
    +3  intent act match
    +4  intent section match
    -1  short chunk penalty
    """

    score = 0
    text_lower = text.lower()

    if SECTION_PATTERN.search(text):
        score += 3

    if ACT_PATTERN.search(text):
        score += 3

    if CASE_PATTERN.search(text):
        score += 2

    if intent["act"] and intent["act"] in text_lower:
        score += 3

    for sec in intent["sections"]:
        if f"section {sec.lower()}" in text_lower:
            score += 4

    if len(text.split()) < MIN_CHUNK_WORDS:
        score -= 1

    return score


# ---------------- LEGAL-AWARE RETRIEVAL ----------------
def retrieve_legal(
    query: str,
    top_k_faiss: int = TOP_K_FAISS,
    final_k: int = FINAL_TOP_K
) -> List[Dict]:
    """
    Retrieves legally relevant chunks with structured metadata.
    """

    intent = extract_legal_intent(query)

    query_vec = model.encode(
        [query],
        normalize_embeddings=True
    ).astype("float32")

    distances, indices = index.search(query_vec, top_k_faiss)

    candidates = []

    for rank, idx in enumerate(indices[0]):
        chunk_text = metadata[idx]["text"]

        # Act-level corpus constraint
        if intent["act"] and intent["act"] not in chunk_text.lower():
            continue

        legal_meta = extract_chunk_metadata(chunk_text)
        legal_score = compute_legal_score(chunk_text, intent)

        candidates.append({
            "text": chunk_text,
            "legal_score": legal_score,
            "faiss_score": float(distances[0][rank]),
            "acts": legal_meta["acts"],
            "sections": legal_meta["sections"],
            "citations": legal_meta["citations"],
            "source": "faiss_index"
        })

    # Relax constraint if over-filtered
    if len(candidates) < final_k:
        candidates = []
        for rank, idx in enumerate(indices[0]):
            chunk_text = metadata[idx]["text"]

            legal_meta = extract_chunk_metadata(chunk_text)
            legal_score = compute_legal_score(chunk_text, intent)

            candidates.append({
                "text": chunk_text,
                "legal_score": legal_score,
                "faiss_score": float(distances[0][rank]),
                "acts": legal_meta["acts"],
                "sections": legal_meta["sections"],
                "citations": legal_meta["citations"],
                "source": "faiss_index"
            })

    # NOTE: faiss_score assumed higher-is-better (cosine / IP index)
    reranked = sorted(
        candidates,
        key=lambda x: (x["legal_score"], x["faiss_score"]),
        reverse=True
    )

    return reranked[:final_k]

'''
# ---------------- DEMO ----------------
if __name__ == "__main__":

    print("\n⚖️ LawAid — Legal-Aware Retriever (Structured Output)")
    print("Type 'exit' to quit\n")

    while True:
        query = input("🔎 Legal Query: ").strip()

        if query.lower() == "exit":
            break

        results = retrieve_legal(query)

        print("\n📚 Retrieved Legal Evidence:\n")

        for i, r in enumerate(results, 1):
            print(f"--- Result {i} | legal_score={r['legal_score']} ---")
            print(f"Acts     : {r['acts']}")
            print(f"Sections : {r['sections']}")
            print(f"Citation : {r['citations']}")
            print(r["text"][:900])
            print()
'''