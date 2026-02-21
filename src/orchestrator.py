"""
Orchestrator: LangChain-native pipeline (LCEL, RunnableParallel).
Runs: query_understanding -> retrieval -> synthesis -> CRAG -> risk + contradiction.
"""

from typing import List, Dict, Any, Optional
from langchain_core.documents import Document
from langchain_core.runnables import RunnableParallel, RunnableLambda

from src.document_loader import load_documents
from src.chunker import chunk_all_documents
from src.retriever import build_retriever, LangChainRetriever
from src.agents import (
    query_understanding,
    synthesize_answer,
    grade_hallucination,
    flag_risks,
    detect_contradictions,
)
from langchain_ollama import ChatOllama

try:
    from config import TOP_K, LLM_MODEL
except ImportError:
    TOP_K = 6
    LLM_MODEL = "llama3.1"

CRAG_MAX_RETRIES = 1
_retriever: Optional[LangChainRetriever] = None
_llm: Optional[ChatOllama] = None


def _get_llm() -> ChatOllama:
    global _llm
    if _llm is None:
        _llm = ChatOllama(model=LLM_MODEL, temperature=0)
    return _llm


def _get_retriever() -> LangChainRetriever:
    global _retriever
    if _retriever is None:
        docs = load_documents()
        documents = chunk_all_documents(docs, hierarchical=True)
        _retriever = build_retriever(documents)
    return _retriever


def _enrich_chunks(docs: List[Document]) -> List[Document]:
    """For hierarchical RAG: use parent_text for synthesis when available."""
    enriched = []
    for d in docs:
        meta = d.metadata.copy()
        if meta.get("chunk_type") == "child" and meta.get("parent_text"):
            enriched.append(Document(page_content=meta["parent_text"], metadata=meta))
        else:
            enriched.append(d)
    return enriched


def _docs_to_chunk_dicts(docs: List[Document]) -> List[Dict[str, Any]]:
    """Convert Documents to chunk dicts for backward-compatible output."""
    return [
        {
            "text": d.page_content,
            "document_id": d.metadata.get("document_id", ""),
            "section_number": d.metadata.get("section_number", ""),
            "section_title": d.metadata.get("section_title", ""),
            "parent_text": d.metadata.get("parent_text", ""),
            "chunk_type": d.metadata.get("chunk_type", "child"),
        }
        for d in docs
    ]


def _run_risk_and_contradiction_parallel(
    answer: str,
    chunks: List[Document],
) -> Dict[str, Any]:
    """Run Risk and Contradiction agents in parallel using RunnableParallel."""
    llm = _get_llm()
    parallel = RunnableParallel(
        risks=RunnableLambda(
            lambda x: flag_risks(x["answer"], x["chunks"], llm=llm)
        ),
        contradictions=RunnableLambda(
            lambda x: detect_contradictions(x["chunks"], llm=llm)
        ),
    )
    return parallel.invoke({"answer": answer, "chunks": chunks})


def run_pipeline(
    user_query: str,
    conversation_history: Optional[List[Dict[str, str]]] = None,
    top_k: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Execute the full RAG pipeline (LangChain-native).

    Returns:
        Dict with answer, references, risks, contradictions, contexts.
    """
    retriever = _get_retriever()
    llm = _get_llm()
    k = top_k or TOP_K

    qa_out = query_understanding(user_query, conversation_history, llm=llm)
    refined_query = qa_out.get("refined_query", user_query)
    hypothetical_answer = qa_out.get("hypothetical_answer") or user_query
    intent = qa_out.get("intent", "factual")
    target_document = qa_out.get("target_document", "all")
    document_id_filter = target_document if target_document != "all" else None
    preserve_diversity = intent == "cross_document"

    chunks_docs: List[Document] = []
    answer: Optional[str] = None
    crag_retries = 0

    while crag_retries <= CRAG_MAX_RETRIES:
        chunks_docs = retriever.invoke(
            vector_query=hypothetical_answer,
            bm25_query=refined_query,
            document_id_filter=document_id_filter,
            preserve_diversity=preserve_diversity,
            k=k,
        )
        if not chunks_docs:
            return {
                "answer": "No relevant contract sections were found for your question.",
                "references": [],
                "risks": [],
                "contradictions": [],
                "contexts": [],
            }

        enriched = _enrich_chunks(chunks_docs)
        answer = synthesize_answer(user_query, enriched, conversation_history, llm=llm)

        grade = grade_hallucination(answer, chunks_docs, llm=llm)
        if not grade.get("has_hallucination"):
            break
        suggested = grade.get("suggested_refined_query", "").strip()
        if suggested and crag_retries < CRAG_MAX_RETRIES:
            refined_query = suggested
            hypothetical_answer = suggested
            crag_retries += 1
        else:
            break

    result = _run_risk_and_contradiction_parallel(answer or "", chunks_docs)

    chunks_dicts = _docs_to_chunk_dicts(chunks_docs)
    seen = set()
    references = []
    for c in chunks_dicts:
        key = (c.get("document_id"), c.get("section_number"), c.get("section_title"))
        if key not in seen:
            seen.add(key)
            references.append({
                "document_id": c.get("document_id", ""),
                "section_number": c.get("section_number", ""),
                "section_title": c.get("section_title", ""),
            })

    return {
        "answer": answer or "",
        "references": references,
        "risks": result["risks"],
        "contradictions": result["contradictions"],
        "contexts": [c["text"] for c in chunks_dicts],
    }
