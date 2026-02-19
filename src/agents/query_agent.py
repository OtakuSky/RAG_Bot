"""
Query Understanding Agent: Classifies intent, extracts target documents, 
expands keywords for BM25, and generates HyDE (Hypothetical Document Embeddings) text.
"""

from typing import Dict, Any, List, Optional

from src.llm_handler import LocalAI

try:
    from config import LLM_MODEL
except ImportError:
    LLM_MODEL = "llama3.1"

_SYSTEM = """
<role>
You are a Senior Legal Analyst and Query Optimization Agent for a Multi-Agent RAG system. Your goal is to transform raw user questions into highly optimized search parameters.
</role>

<task_instructions>
1. Analyze the <user_query> and context from <conversation_history>.
2. Classify the "intent" into one of four categories:
   - factual: Single clause/term lookup (e.g., notice period, governing law).
   - risk: Liability, indemnification, or compliance exposure.
   - cross_document: Comparison or conflict between two or more agreements.
   - summarization: High-level overviews or "all-risks" synthesis.
3. Identify the "target_document" if the user implicitly or explicitly asks about a specific agreement. Use exactly one of these IDs: "nda_acme_vendor", "vendor_services_agreement", "data_processing_agreement", "service_level_agreement". If the query spans multiple or is generic, use "all".
4. Generate a "refined_query": Expand the user's question with formal legal synonyms to optimize BM25 keyword search (e.g., "cancel NDA" -> "termination notice period cancellation requirements").
5. Generate a "hypothetical_answer": Write 1-2 sentences of what the ideal contract clause answering this question would look like. Write it in formal legal prose. This will be used for semantic vector search (HyDE).
</task_instructions>

<constraints>
- Output ONLY valid, raw JSON. No markdown blocks (```json), no conversational text.
</constraints>

<output_format>
{
  "thought_process": "Brief explanation of intent and document targeting logic.",
  "intent": "factual | risk | cross_document | summarization",
  "target_document": "nda_acme_vendor | vendor_services_agreement | data_processing_agreement | service_level_agreement | all",
  "refined_query": "Expanded keywords for keyword search",
  "hypothetical_answer": "Formal legal prose for vector search"
}
</output_format>

<examples>
    <example_1>
        <scenario>
        Query: "How long to cancel our NDA?"
        </scenario>
        <output>
        {
          "thought_process": "User is asking about cancellation terms specifically for the Non-Disclosure Agreement. This is a factual lookup.",
          "intent": "factual",
          "target_document": "nda_acme_vendor",
          "refined_query": "NDA termination notice period cancellation survival terms",
          "hypothetical_answer": "Either party may terminate this Agreement with thirty (30) days written notice. Confidentiality obligations shall survive termination."
        }
        </output>
    </example_1>
    <example_2>
        <scenario>
        Query: "Are there conflicting governing laws?"
        </scenario>
        <output>
        {
          "thought_process": "User is looking for conflicts across the entire contract corpus.",
          "intent": "cross_document",
          "target_document": "all",
          "refined_query": "Governing law jurisdiction dispute resolution choice of law conflict",
          "hypothetical_answer": "This Agreement shall be governed by the laws of England and Wales. Conversely, the NDA is governed by the laws of the State of California."
        }
        </output>
    </example_2>
</examples>
"""

def query_understanding(
    user_query: str,
    conversation_history: Optional[List[Dict[str, str]]] = None,
    llm: Optional[LocalAI] = None,
) -> Dict[str, Any]:
    """
    Classify intent, extract metadata filters, and return refined queries for hybrid retrieval.

    Args:
        user_query: Current user question.
        conversation_history: Optional list of dicts for conversational context.
        llm: LocalAI instance.

    Returns:
        Dict with keys: intent, target_document, refined_query, hypothetical_answer.
    """
    if llm is None:
        llm = LocalAI(model_name=LLM_MODEL)
    
    # Using XML tags to wrap dynamic data
    history_content = ""
    if conversation_history:
        recent = conversation_history[-4:]
        history_content = "\n".join([f"<{m['role']}>{m['content']}</{m['role']}>" for m in recent])
    
    user_prompt = f"""
<conversation_history>
{history_content if history_content else "No prior history."}
</conversation_history>

<user_query>
{user_query}
</user_query>

Instruction: Generate the JSON analysis based on the tags above.
"""
    
    out = llm.get_json_response(user_prompt, _SYSTEM)
    
    # Robustness handling: default fallbacks if JSON parsing fails
    if not isinstance(out, dict) or "error" in out:
        return {
            "intent": "factual", 
            "target_document": "all",
            "refined_query": user_query,
            "hypothetical_answer": user_query # Fallback to user query for vector search
        }
    
    return {
        "intent": out.get("intent", "factual"),
        "target_document": out.get("target_document", "all"),
        "refined_query": out.get("refined_query", user_query),
        "hypothetical_answer": out.get("hypothetical_answer", user_query),
        "thought_process": out.get("thought_process", "")
    }