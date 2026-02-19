"""
Answer Synthesis Agent: Produces grounded, cited answers using XML-structured 
prompts to ensure high-fidelity legal analysis.
"""

from typing import Dict, Any, List, Optional
from src.llm_handler import LocalAI

try:
    from config import LLM_MODEL
except ImportError:
    LLM_MODEL = "llama3.1"

_SYSTEM = """
<role>
You are an expert Legal Analyst specializing in contract review. Your objective is to provide precise, grounded answers to user questions using ONLY the provided legal excerpts.
</role>

<task_instructions>
1. Analyze the information provided in <contract_excerpts>.
2. Base every claim on the provided text. If information is missing, state: "The provided documents do not contain this information."
3. Cite sources inline using the format: [document_id, Section section_number].
4. Maintain a formal, concise professional tone. Use short quotes where precision is required.
</task_instructions>

<constraints>
- Never use outside knowledge or "common sense" legal advice; use only the XML context.
- Ensure every paragraph contains at least one citation.
- If multiple documents are referenced, clearly distinguish which obligation belongs to which document.
</constraints>

<output_format>
Your response should be natural language text with inline citations. No JSON is required for this agent.
</output_format>
"""

def _format_context(chunks: List[Dict[str, Any]]) -> str:
    """Format retrieved chunks using XML tags for better LLM parsing."""
    parts = []
    for i, c in enumerate(chunks, 1):
        doc = c.get("document_id", "unknown")
        sec = c.get("section_number", "N/A")
        title = c.get("section_title", "Untitled")
        text = c.get("text", "")
        
        # Wrapping each excerpt in a specific XML tag with metadata attributes
        excerpt = f"""
<excerpt index="{i}" doc_id="{doc}" section="{sec}" title="{title}">
{text}
</excerpt>"""
        parts.append(excerpt)
    return "\n".join(parts)

def synthesize_answer(
    user_query: str,
    chunks: List[Dict[str, Any]],
    conversation_history: Optional[List[Dict[str, str]]] = None,
    llm: Optional[LocalAI] = None,
) -> str:
    """
    Generates a cited answer grounded in the provided XML context.
    """
    if llm is None:
        llm = LocalAI(model_name=LLM_MODEL)

    context_block = _format_context(chunks)
    
    # Format history with structural tags
    history_block = ""
    if conversation_history:
        recent = conversation_history[-4:]
        history_items = "\n".join([f"<{m['role']}>{m['content']}</{m['role']}>" for m in recent])
        history_block = f"<conversation_history>\n{history_items}\n</conversation_history>\n"

    user_prompt = f"""
{history_block}
<contract_excerpts>
{context_block}
</contract_excerpts>

<user_question>
{user_query}
</user_question>

Instruction: Provide a grounded, cited answer based on the excerpts above.
"""

    return llm.get_response(user_prompt, _SYSTEM)