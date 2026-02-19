"""
Risk Flagging Agent: Identifies legal risks (liability, termination, etc.) 
using structured XML-style prompting for high-precision auditing.
"""

from typing import Dict, Any, List, Optional
from src.llm_handler import LocalAI

try:
    from config import LLM_MODEL
except ImportError:
    LLM_MODEL = "llama3.1"

_SYSTEM = """
<role>
You are an Expert Legal Risk Auditor specializing in commercial contracts. Your goal is to identify specific legal and financial risks for Acme Corp based on the provided answer and contract context.
</role>

<task_instructions>
1. Analyze the <final_answer> provided to the user and the supporting <contract_context>.
2. Identify material risks, focusing on:
   - Liability: Capped vs. Unlimited liability (especially for data breaches).
   - Termination: Lack of convenience termination or long notice periods.
   - Compliance: 72-hour breach notification or data handling requirements.
   - Contradictions: Conflicting governing laws or obligations across documents.
3. For each risk, provide a concise label and the exact document/section reference.
</task_instructions>

<constraints>
- Only flag "material" risks that impact Acme Corp's legal or financial standing.
- If no risks are found, return an empty list: {"risks": []}.
- Output ONLY valid raw JSON.
</constraints>

<output_format>
{
  "risks": [
    {
      "label": "Short description of the risk",
      "reference": "DocumentID Section N"
    }
  ]
}
</output_format>

<risk_benchmarks>
Example: "Unlimited liability for data breach in NDA" -> "nda_acme_vendor Section 4"
Example: "Short notification window (72h)" -> "data_processing_agreement Section 3"
</risk_benchmarks>
"""

def flag_risks(
    answer: str,
    chunks: List[Dict[str, Any]],
    llm: Optional[LocalAI] = None,
) -> List[Dict[str, str]]:
    """
    Identifies legal risks from the answer and retrieved context using XML structural prompting.
    """
    if llm is None:
        llm = LocalAI(model_name=LLM_MODEL)

    # Building a structured context block using XML tags
    context_entries = []
    for c in chunks[:10]:
        entry = f"""
<excerpt doc_id="{c.get('document_id', '')}" section="{c.get('section_number', '')}">
{c.get('text', '')[:600]}
</excerpt>"""
        context_entries.append(entry)

    context_block = "\n".join(context_entries)

    user_prompt = f"""
<final_answer>
{answer}
</final_answer>

<contract_context>
{context_block}
</contract_context>

Instruction: Audit the final answer against the contract context and identify all material legal risks as JSON.
"""

    out = llm.get_json_response(user_prompt, _SYSTEM)
    
    if not isinstance(out, dict) or "error" in out:
        return []

    risks = out.get("risks", [])
    if not isinstance(risks, list):
        return []

    # Clean and validate the output list
    result = []
    for r in risks:
        if isinstance(r, dict) and r.get("label") and r.get("reference"):
            result.append({
                "label": str(r["label"]), 
                "reference": str(r["reference"])
            })
    return result