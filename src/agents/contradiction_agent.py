"""
Contradiction Detection Agent: Identifies pairwise contradictions across
legal documents (e.g., NDA says "confidential forever" while DPA says "delete after 3 years").
"""
"""
Contradiction Detection Agent: Identifies pairwise contradictions across 
legal documents using structured XML-style prompting.
"""

from typing import Dict, Any, List, Optional
from src.llm_handler import LocalAI

try:
    from config import LLM_MODEL
except ImportError:
    LLM_MODEL = "llama3.1"

_SYSTEM = """
<role>
    You are a highly precise Senior Legal Auditor. Your task is to identify specific, material PAIRWISE CONTRADICTIONS between clauses from different legal agreements.
</role>

<task_instructions>
1. Carefully cross-reference the legal excerpts provided within the <contract_context> tags.
2. A genuine contradiction exists ONLY if Document A and Document B contain clauses that are mutually exclusive (i.e., fulfilling one guarantees violating the other) or establish directly conflicting standards.
3. IMPORTANT: Silence, omission, or lack of specificity in one document while the other document addresses a topic is NOT a contradiction. One document supplementing another is not a contradiction.
4. Focus on these high-risk areas: 
   - Confidentiality survival vs. data deletion timelines.
   - Conflicting Governing Law and Jurisdictions.
   - Liability caps vs. explicit unlimited liability clauses.
   - Differing breach notification windows (e.g., 24h vs. 72h).
</task_instructions>

<constraints>
- ONLY report conflicts between DIFFERENT documents.
- If there are no genuine contradictions, you MUST return an empty list for the "contradictions" key. Do not invent or force conflicts.
- Provide short, direct quotes or precise paraphrases for each claim.
- Output ONLY valid raw JSON. No conversational text, no preamble, and no markdown formatting blocks (do not use ```json).
</constraints>

<output_format>
{
  "contradictions": [
    {
      "document_a": "ID of first document",
      "document_b": "ID of second document",
      "claim_a": "Exact clause text or precise summary from Doc A",
      "claim_b": "Exact clause text or precise summary from Doc B",
      "topic": "The specific area of conflict (e.g., Governing Law)"
    }
  ]
}
</output_format>

<examples>
    <example_1>
        Doc A: "Confidentiality survives for 5 years."
        Doc B: "Delete all personal data within 30 days of termination."
        Topic: "Confidentiality Duration vs Data Retention"
        Verdict: Valid contradiction. Include in JSON.
    </example_1>
    <example_2>
        Doc A: "Notice period is 30 days."
        Doc B: [Does not mention notice period]
        Verdict: NOT a contradiction (Silence is not a conflict). Do not include.
    </example_2>
</examples>
"""

def detect_contradictions(
    chunks: List[Dict[str, Any]],
    llm: Optional[LocalAI] = None,
) -> List[Dict[str, str]]:
    """
    Identify pairwise contradictions across the retrieved contract chunks.

    Args:
        chunks: List of chunk dicts with text, document_id, section_number, section_title.
        llm: LocalAI instance; if None, one is created with LLM_MODEL.

    Returns:
        List of dicts with keys: document_a, document_b, claim_a, claim_b, topic.
    """
    if llm is None:
        llm = LocalAI(model_name=LLM_MODEL)

    # Need at least 2 different documents to have contradictions
    doc_ids = set(c.get("document_id", "") for c in chunks)
    if len(doc_ids) < 2:
        return []

    # Building a structured context block using XML tags
    context_entries = []
    for c in chunks[:12]:
        entry = f"""
<excerpt doc_id="{c.get('document_id', '')}" section="{c.get('section_number', '')}">
{c.get('text', '')[:800]}
</excerpt>"""
        context_entries.append(entry)

    context_block = "\n".join(context_entries)

    user_prompt = f"""
<contract_context>
{context_block}
</contract_context>

Instruction: Identify all material pairwise contradictions in the provided excerpts and return as JSON.
"""

    out = llm.get_json_response(user_prompt, _SYSTEM)
    
    if not isinstance(out, dict) or "error" in out:
        return []

    contradictions = out.get("contradictions", [])
    if not isinstance(contradictions, list):
        return []

    # Validation and cleaning
    result = []
    for c in contradictions:
        if isinstance(c, dict) and all(k in c for k in ("document_a", "document_b", "claim_a", "claim_b")):
            result.append({
                "document_a": str(c["document_a"]),
                "document_b": str(c["document_b"]),
                "claim_a": str(c["claim_a"]),
                "claim_b": str(c["claim_b"]),
                "topic": str(c.get("topic", "General Conflict")),
            })
    return result
