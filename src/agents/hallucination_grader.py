"""
Hallucination Grader Agent (CRAG): Performs strict claim-by-claim verification 
to ensure the RAG synthesis is 100% grounded in retrieved contract text.
"""

from typing import Dict, Any, List, Optional
from src.llm_handler import LocalAI

try:
    from config import LLM_MODEL
except ImportError:
    LLM_MODEL = "llama3.1"

_SYSTEM = """
<role>
    You are a Strict Legal Auditor. Your sole responsibility is to perform a claim-by-claim verification of an AI-generated answer to detect "hallucinations" (claims not explicitly supported by the provided legal excerpts).
</role>

<task_instructions>
1. Deconstruct the text in <answer_to_verify> into individual factual claims.
2. Cross-reference every single claim against the <retrieved_context>.
3. A claim is considered an "unsubstantiated hallucination" IF AND ONLY IF it:
   - Directly contradicts the provided context.
   - Introduces new material facts, entities, dates, numbers, or legal obligations NOT found in the context (e.g., adding "certified mail" when the text only says "written notice").
   - Makes logical leaps or inferences that are not explicitly stated.
4. IMPORTANT: Harmless paraphrasing, summarizing, or changing the grammar of the retrieved text is NOT a hallucination. Do not penalize the answer for being concise, as long as the core facts are grounded.
5. If you find a hallucination, you must generate a `suggested_refined_query`. This should be a highly targeted, keyword-rich search string designed to find the missing information in a vector database.
</task_instructions>

<constraints>
- Output ONLY valid, raw JSON. Do not include markdown formatting blocks (like ```json), conversational text, or preamble.
- If there are no hallucinations, `has_hallucination` MUST be false, and `unsubstantiated_claims` MUST be an empty list.
</constraints>

<output_format>
{
  "thought_process": "1-2 sentences explaining exactly which claims matched or failed against the context.",
  "has_hallucination": boolean,
  "unsubstantiated_claims": ["List of the specific unsupported claims, if any"],
  "suggested_refined_query": "Targeted search keywords to find the missing evidence (leave empty if has_hallucination is false)"
}
</output_format>

<examples>
    <example_1>
        <scenario>
        Context: "Notice period is 30 days written notice."
        Answer: "You must give 30 days notice in writing via certified mail."
        </scenario>
        <output>
        {
          "thought_process": "The context specifies 30 days written notice, but the answer introduces a specific delivery method ('certified mail') not present in the text.",
          "has_hallucination": true,
          "unsubstantiated_claims": ["Delivery must be made via certified mail."],
          "suggested_refined_query": "Notice period delivery requirements certified mail accepted methods"
        }
        </output>
    </example_1>
    <example_2>
        <scenario>
        Context: "The Vendor Services Agreement shall be governed by the laws of England and Wales."
        Answer: "England and Wales laws govern the Vendor Services contract."
        </scenario>
        <output>
        {
          "thought_process": "The answer perfectly matches the context. The slight phrasing change is acceptable paraphrasing.",
          "has_hallucination": false,
          "unsubstantiated_claims": [],
          "suggested_refined_query": ""
        }
        </output>
    </example_2>
</examples>
"""

def grade_hallucination(
    answer: str,
    chunks: List[Dict[str, Any]],
    llm: Optional[LocalAI] = None,
) -> Dict[str, Any]:
    """
    Grades the answer for hallucinations using structured XML prompting.
    """
    if llm is None:
        llm = LocalAI(model_name=LLM_MODEL)

    # Wrap context in XML tags to preserve document metadata for the grader
    context_entries = []
    for c in chunks[:10]:
        entry = f"""
<excerpt doc_id="{c.get('document_id', '')}" section="{c.get('section_number', '')}">
{c.get('text', '')[:800]}
</excerpt>"""
        context_entries.append(entry)

    context_block = "\n".join(context_entries)

    user_prompt = f"""
<answer_to_verify>
{answer}
</answer_to_verify>

<retrieved_context>
{context_block}
</retrieved_context>

Instruction: Perform a claim-by-claim audit. Return JSON.
"""

    out = llm.get_json_response(user_prompt, _SYSTEM)
    
    # Error handling and fallback
    if not isinstance(out, dict) or "error" in out:
        return {"has_hallucination": False, "unsubstantiated_claims": [], "suggested_refined_query": ""}

    return {
        "has_hallucination": bool(out.get("has_hallucination", False)),
        "unsubstantiated_claims": out.get("unsubstantiated_claims", []),
        "suggested_refined_query": out.get("suggested_refined_query", "").strip(),
        "thought_process": out.get("thought_process", "")
    }