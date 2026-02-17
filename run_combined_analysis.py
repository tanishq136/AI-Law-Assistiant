"""
run_combined_analysis.py

Combines:
    - legal_aware_retrival.py
    - legal_hierarchy_engine.py
"""

import re
from pprint import pprint

from legal_aware_retrival import retrieve_legal
from legal_hierarchy_engine import build_legal_hierarchy


# -------------------------------------------------------
# MAIN FUNCTION
# -------------------------------------------------------

def run(query: str):

    # 1️⃣ Retrieve relevant legal chunks
    retrieval_output = retrieve_legal(query)

    if not retrieval_output:
        return None

    # Extract retrieved text safely
    if isinstance(retrieval_output, dict):
        retrieved_items = retrieval_output.get("retrieved_chunks", [])
    else:
        retrieved_items = retrieval_output

    if not retrieved_items:
        return None

    # 2️⃣ SAFE TEXT NORMALIZATION
    # Convert everything to string safely before joining
    cleaned_chunks = []

    for item in retrieved_items:
        if isinstance(item, str):
            cleaned_chunks.append(item)
        elif isinstance(item, dict):
            # If retrieval returns dict chunks with "text"
            cleaned_chunks.append(str(item.get("text", "")))
        else:
            cleaned_chunks.append(str(item))

    combined_text = " ".join(cleaned_chunks)

    # 3️⃣ Extract sections
    retrieved_sections = re.findall(
        r"Section\s+(\d+)",
        combined_text,
        re.IGNORECASE
    )

    retrieved_sections = list(set(retrieved_sections))

    # 4️⃣ Build legal hierarchy
    hierarchy_output = build_legal_hierarchy(
        query=query,
        retrieved_sections=retrieved_sections
    )

    # 5️⃣ Combined Output
    return {
        "query": query,
        "retrieval_results": retrieval_output,
        "hierarchy_analysis": hierarchy_output
    }



if __name__ == "__main__":

    print("\n⚖️ LawAid — Legal Aware Retrieval + Hierarchy Engine")
    print("Type 'exit' to quit\n")

    while True:
        query = input("🔎 Legal Query: ").strip()

        if query.lower() == "exit":
            break

        output = run(query)

        print("\n==============================")
        print("📦 Combined Legal Output")
        print("==============================\n")

        pprint(output)
        print()
