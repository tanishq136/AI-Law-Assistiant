# legal_rule_resolver.py

from typing import Dict, List

# Known arrest-related provisions (domain knowledge)
CRPC_ARREST_SECTIONS = {
    "41": "Police may arrest without warrant in cognizable offences",
    "42": "Arrest for refusal to give name/address (non-cognizable)",
    "43": "Arrest by private person",
    "151": "Preventive arrest",
}


def resolve_applicable_sections(evidence_pack: Dict) -> Dict:
    """
    Resolves applicable legal sections from evidence pack.
    """

    applicable = []

    for ev in evidence_pack.get("evidence", []):

        # 🔒 Act filter
        acts = [a.lower() for a in ev.get("acts", [])]
        if "crpc" not in acts:
            continue

        for sec in ev.get("sections", []):
            sec_clean = sec.strip()

            if sec_clean in CRPC_ARREST_SECTIONS:
                applicable.append({
                    "section": sec_clean,
                    "act": "CrPC",
                    "principle": CRPC_ARREST_SECTIONS[sec_clean],
                    "source_id": ev["id"]
                })

    # Deduplicate
    unique = {a["section"]: a for a in applicable}.values()
    unique = list(unique)

    if not unique:
        return {
            "applicable_sections": [],
            "primary_section": None,
            "legal_position": "No clear arrest provision found"
        }

    # Priority: Section 41 is primary arrest power
    primary = next(
        (u for u in unique if u["section"] == "41"),
        unique[0]
    )

    return {
        "applicable_sections": unique,
        "primary_section": primary,
        "legal_position": f"Police arrest without warrant is governed primarily by Section {primary['section']} CrPC"
    }
