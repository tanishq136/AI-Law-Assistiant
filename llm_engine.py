"""
legal_reasoning_engine.py

Consumes structured combined output from run_combined_analysis.py
Adds:
- Context memory
- Context shift detection
- LLM reasoning layer
"""

from typing import Dict, List, Optional
import json


# ---------------- STRUCTURED MEMORY ---------------- #

class ConversationState:

    def __init__(self):
        self.active_domain: Optional[str] = None
        self.active_stage: Optional[str] = None
        self.active_family: Optional[str] = None
        self.active_sections: List[str] = []
        self.turn_count: int = 0

    def update(self, hierarchy: Dict):

        domains = hierarchy.get("domains_detected", [])
        if isinstance(domains, list) and len(domains) > 0:
            self.active_domain = domains[0]
        else:
            self.active_domain = None

        procedural = hierarchy.get("procedural_stage", {})
        if procedural:
            self.active_stage = procedural.get("stage")

        criminal = hierarchy.get("criminal_severity", {})
        if criminal:
            self.active_family = criminal.get("family")

        self.active_sections = hierarchy.get("all_sections_detected", [])
        self.turn_count += 1

    def detect_context_shift(self, new_hierarchy: Dict) -> bool:

        new_domains = new_hierarchy.get("domains_detected", [])
        if not new_domains:
            return False

        if self.active_domain and new_domains[0] != self.active_domain:
            return True

        return False


# ---------------- LLM ENGINE ---------------- #

class LegalReasoningEngine:

    def __init__(self, llm_client):
        self.llm = llm_client
        self.memory = ConversationState()

    def build_prompt(self, combined_output: Dict, context_shift: bool) -> str:

        query = combined_output["query"]
        retrieval_results = combined_output["retrieval_results"]
        hierarchy = combined_output["hierarchy_analysis"]

        evidence = "\n\n".join(
            [r["text"][:1000] for r in retrieval_results]
        )

        structured_hierarchy = json.dumps(hierarchy, indent=2,default=list)

        shift_note = ""
        if context_shift:
            shift_note = "\nNOTE: The user has shifted legal context.\n"

        prompt = f"""
You are LawAid, an advanced legal reasoning system.

Rules:
- Use ONLY the retrieved evidence.
- Do NOT invent sections.
- If hierarchy exists, explain escalation or classification clearly.
- If cross_domain_conflict is true, explain interaction between domains.
- Maintain contextual continuity unless context shift is noted.

{shift_note}

USER QUERY:
{query}

STRUCTURED LEGAL HIERARCHY:
{structured_hierarchy}

RETRIEVED LEGAL EVIDENCE:
{evidence}

Provide:
1. Direct answer
2. Legal reasoning
3. Relevant section explanation
4. Domain clarification (if needed)
"""

        return prompt

    def generate(self, combined_output: Dict) -> str:

        hierarchy = combined_output["hierarchy_analysis"]

        context_shift = self.memory.detect_context_shift(hierarchy)

        prompt = self.build_prompt(combined_output, context_shift)

        answer = self.llm.generate(prompt)

        self.memory.update(hierarchy)

        return answer
