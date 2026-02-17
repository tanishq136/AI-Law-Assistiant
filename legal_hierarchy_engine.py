"""
legal_hierarchy_engine.py

Responsible for:
    - Intent classification
    - Domain confidence scoring
    - Section filtering
    - Procedural stage structuring
    - Cross-domain conflict detection
    - Final structured hierarchy output
"""


# -------------------------------------------------------
# INTENT CLASSIFICATION
# -------------------------------------------------------

def classify_intent(query: str):
    q = query.lower()

    if "bail" in q:
        return "procedural_bail", "CrPC"

    if "arrest" in q or "fir" in q:
        return "criminal_procedure", "CrPC"

    return "general_query", None


# -------------------------------------------------------
# STATIC LEGAL CONFIGURATION
# -------------------------------------------------------

BAIL_SECTIONS = ["436", "437", "438", "439", "167"]

# Valid CrPC Sections (1–599)
CRPC_VALID = {str(i) for i in range(1, 600)}


# -------------------------------------------------------
# MAIN HIERARCHY BUILDER
# -------------------------------------------------------

def build_legal_hierarchy(query: str, retrieved_sections: list):

    intent, statute = classify_intent(query)

    # ---------------- DOMAIN CONFIDENCE ----------------
    domain_scores = {
    "criminal": 0.0,
    "procedural": 0.0,
    "constitutional": 0.0,
    "civil": 0.0,
    }

    if statute == "CrPC":
        domain_scores["criminal"] = 0.95
        domain_scores["procedural"] = 0.92

    if "article" in query.lower():
        domain_scores["constitutional"] = 0.75

# 🔥 MUST RETURN LIST, NOT DICT
    final_domains = [
    domain
    for domain, score in domain_scores.items()
    if score >= 0.5
    ]

    # ---------------- CLEAN SECTION FILTERING ----------------
    filtered_sections = []

    if intent == "procedural_bail":
        for sec in retrieved_sections:
            if sec in BAIL_SECTIONS and sec in CRPC_VALID:
                filtered_sections.append(sec)

    # Remove duplicates
    filtered_sections = list(set(filtered_sections))

    # ---------------- PROCEDURAL STAGE STRUCTURE ----------------
    procedural_stage = {}

    if intent == "procedural_bail":
        procedural_stage = {
            "stage": "bail",
            "sub_types": [
                "bailable_offence",
                "non_bailable_magistrate",
                "anticipatory_bail",
                "sessions_high_court_bail",
            ],
            "sections": filtered_sections,
        }

    # ---------------- CROSS-DOMAIN CONFLICT ----------------
    cross_domain_conflict = (
        "civil" in final_domains and "criminal" in final_domains
    )

    # ---------------- CONFIDENCE SCORING ----------------
    if intent == "procedural_bail":
        confidence_score = 0.88
    elif intent == "criminal_procedure":
        confidence_score = 0.80
    else:
        confidence_score = 0.72

    # ---------------- FINAL STRUCTURED OUTPUT ----------------
    return {
    "domains_detected": final_domains,   # must be list
    "all_sections_detected": list(filtered_sections),
    "criminal_severity": {},
    "civil_remedies": {},
    "procedural_stage": procedural_stage,
    "constitutional_relevance": [],
    "cross_domain_conflict": cross_domain_conflict,
    "confidence_score": confidence_score,
    }
