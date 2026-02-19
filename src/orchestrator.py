"""
Orchestrator: runs the pipeline query_understanding -> retrieval -> synthesis ->
hallucination_grade (CRAG) -> risk -> contradiction_detection.
Returns final answer, references, risks, and contradictions.
"""

from typing import List, Dict, Any, Optional

from src.document_loader import load_documents
from src.chunker import chunk_all_documents
from src.embedding_store import build_store, search, HybridVectorStore
from src.agents.query_agent import query_understanding
from src.agents.synthesis_agent import synthesize_answer
from src.agents.risk_agent import flag_risks
from src.agents.hallucination_grader import grade_hallucination
from src.agents.contradiction_agent import detect_contradictions

try:
    from config import TOP_K, LLM_MODEL
except ImportError:
    TOP_K = 6
    LLM_MODEL = "llama3.1"

# Max CRAG self-correction retries (avoid infinite loop)
CRAG_MAX_RETRIES = 1

# Module-level store built once on first run
_store: Optional[HybridVectorStore] = None
_llm = None


def _get_llm():
    global _llm
    if _llm is None:
        from src.llm_handler import LocalAI
        _llm = LocalAI(model_name=LLM_MODEL)
    return _llm


def _get_store() -> HybridVectorStore:
    """Build or return cached hybrid vector store from RAG_BOT data."""
    global _store
    if _store is None:
        docs = load_documents() #Loading only txt files
        chunks = chunk_all_documents(docs, hierarchical=True)  # Enable hierarchical RAG
        _store = build_store(chunks)
    return _store


def run_pipeline(
    user_query: str,
    conversation_history: Optional[List[Dict[str, str]]] = None,
    top_k: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Execute the full RAG pipeline: query understanding -> retrieval -> synthesis -> risk.

    Args:
        user_query: Current user question.
        conversation_history: Optional list of {"role": "user"|"assistant", "content": "..."}.
        top_k: Override number of chunks to retrieve; default from config.

    Returns:
        Dict with keys:
          - answer: str
          - references: list of {document_id, section_number, section_title}
          - risks: list of {label, reference}
          - contradictions: list of {document_a, document_b, claim_a, claim_b, topic}
          - contexts: list of raw chunk text strings (for evaluation)
    """
    store = _get_store()
    llm = _get_llm()

    # Query understanding (intent, target_document, refined_query, hypothetical_answer)
    qa_out = query_understanding(user_query, conversation_history, llm=llm)
    refined_query = qa_out.get("refined_query", user_query)
    hypothetical_answer = qa_out.get("hypothetical_answer") or user_query  # HyDE for vector search
    intent = qa_out.get("intent", "factual")
    target_document = qa_out.get("target_document", "all")
    document_id_filter = target_document if target_document != "all" else None

    # For cross_document queries, preserve diversity across documents
    preserve_diversity = (intent == "cross_document")

    k = top_k or TOP_K
    chunks = None
    enriched_chunks = None
    answer = None
    crag_retries = 0

    # CRAG self-correction loop: retrieve -> synthesize -> grade -> re-retrieve if hallucination
    while crag_retries <= CRAG_MAX_RETRIES:
        chunks = search(
            store,
            query=refined_query,
            k=k,
            rerank=True,
            document_id_filter=document_id_filter,
            preserve_diversity=preserve_diversity,
            vector_query=hypothetical_answer,  # HyDE: use hypothetical answer for semantic search
        )
        if not chunks:
            return {
                "answer": "No relevant contract sections were found for your question.",
                "references": [],
                "risks": [],
                "contradictions": [],
                "contexts": [],
            }

        # For hierarchical RAG: use parent_text if available
        enriched_chunks = []
        for c in chunks:
            if c.get("chunk_type") == "child" and c.get("parent_text"):
                ec = c.copy()
                ec["text"] = c["parent_text"]
                enriched_chunks.append(ec)
            else:
                enriched_chunks.append(c)

        answer = synthesize_answer(user_query, enriched_chunks, conversation_history, llm=llm)

        # Hallucination Grader (CRAG)
        grade = grade_hallucination(answer, chunks, llm=llm)
        if not grade.get("has_hallucination"):
            break
        suggested = grade.get("suggested_refined_query", "").strip()
        if suggested and crag_retries < CRAG_MAX_RETRIES:
            refined_query = suggested
            hypothetical_answer = suggested  # On retry, use refined query for both (no new HyDE)
            crag_retries += 1
        else:
            break

    # Risk flagging
    risks = flag_risks(answer, chunks, llm=llm)

    # Contradiction detection (pairwise across documents)
    contradictions = detect_contradictions(chunks, llm=llm)

    # References
    seen = set()
    references = []
    for c in chunks:
        key = (c.get("document_id"), c.get("section_number"), c.get("section_title"))
        if key not in seen:
            seen.add(key)
            references.append({
                "document_id": c.get("document_id", ""),
                "section_number": c.get("section_number", ""),
                "section_title": c.get("section_title", ""),
            })

    return {
        "answer": answer,
        "references": references,
        "risks": risks,
        "contradictions": contradictions,
        "contexts": [c["text"] for c in chunks],
    }
