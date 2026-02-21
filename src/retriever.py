"""
LangChain-native hybrid retriever: EnsembleRetriever (Vector + BM25) + CrossEncoderReranker.
Supports HyDE: vector search uses hypothetical_answer, BM25 uses refined_query.
Preserves document_id_filter and preserve_diversity for cross_document queries.
"""

from typing import List, Optional, Any
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore

try:
    from config import (
        EMBEDDING_MODEL,
        TOP_K,
        HYBRID_SEARCH_ALPHA,
        RERANK_TOP_K,
        RERANK_FINAL_K,
    )
except ImportError:
    EMBEDDING_MODEL = "snowflake-arctic-embed"
    TOP_K = 6
    HYBRID_SEARCH_ALPHA = 0.7
    RERANK_TOP_K = 20
    RERANK_FINAL_K = 6

# LangChain retrievers
from langchain_community.retrievers import BM25Retriever

_HAS_CROSS_ENCODER = False
CrossEncoderReranker = None
HuggingFaceCrossEncoder = None
try:
    from langchain.retrievers.document_compressors import CrossEncoderReranker as _CER
    from langchain_community.cross_encoders import HuggingFaceCrossEncoder as _HCE
    CrossEncoderReranker = _CER
    HuggingFaceCrossEncoder = _HCE
    _HAS_CROSS_ENCODER = True
except ImportError:
    try:
        from langchain_community.document_compressors import CrossEncoderReranker as _CER
        from langchain_community.cross_encoders import HuggingFaceCrossEncoder as _HCE
        CrossEncoderReranker = _CER
        HuggingFaceCrossEncoder = _HCE
        _HAS_CROSS_ENCODER = True
    except ImportError:
        pass


class LangChainRetriever:
    """
    LangChain-native hybrid retriever supporting HyDE.
    Uses EnsembleRetriever (Vector + BM25) + optional CrossEncoderReranker.
    """

    def __init__(
        self,
        vector_retriever: Any,
        bm25_retriever: BM25Retriever,
        compressor: Optional[Any] = None,
        hybrid_weights: tuple[float, float] = (0.7, 0.3),
        k: int = RERANK_FINAL_K,
        k_retrieve: int = RERANK_TOP_K,
    ):
        self.vector_retriever = vector_retriever
        self.bm25_retriever = bm25_retriever
        self.compressor = compressor
        self.hybrid_weights = hybrid_weights
        self.k = k
        self.k_retrieve = k_retrieve

    def invoke(
        self,
        vector_query: str,
        bm25_query: str,
        document_id_filter: Optional[str] = None,
        preserve_diversity: bool = False,
        k: Optional[int] = None,
    ) -> List[Document]:
        """Retrieve with HyDE: vector uses vector_query, BM25 uses bm25_query."""
        top_n = k if k is not None else self.k
        # Run both retrievers
        vector_docs = self.vector_retriever.invoke(vector_query)
        bm25_docs = self.bm25_retriever.invoke(bm25_query)

        # Reciprocal Rank Fusion
        k_rrf = 60
        doc_scores: dict[str, float] = {}
        for rank, doc in enumerate(vector_docs):
            key = (doc.page_content[:200], str(doc.metadata))
            doc_scores[key] = doc_scores.get(key, 0) + self.hybrid_weights[0] / (k_rrf + rank + 1)
        for rank, doc in enumerate(bm25_docs):
            key = (doc.page_content[:200], str(doc.metadata))
            doc_scores[key] = doc_scores.get(key, 0) + self.hybrid_weights[1] / (k_rrf + rank + 1)

        seen: set[tuple[str, str]] = set()
        merged: List[tuple[float, Document]] = []
        for doc in vector_docs + bm25_docs:
            key = (doc.page_content[:200], str(doc.metadata))
            if key not in seen:
                seen.add(key)
                merged.append((doc_scores.get(key, 0), doc))
        merged.sort(key=lambda x: x[0], reverse=True)
        candidates = [doc for _, doc in merged[: self.k_retrieve]]

        # document_id_filter
        if document_id_filter:
            matching = [d for d in candidates if d.metadata.get("document_id") == document_id_filter]
            if matching:
                rest = [d for d in candidates if d not in matching]
                candidates = matching + rest

        # Cross-encoder rerank
        if self.compressor:
            try:
                candidates = self.compressor.compress_documents(candidates, bm25_query)
            except Exception as e:
                print(f"[Retriever] Rerank failed: {e}")

        # preserve_diversity
        if preserve_diversity and len(candidates) > top_n:
            top = candidates[: top_n]
            doc_ids = [d.metadata.get("document_id", "") for d in top]
            if len(set(doc_ids)) < len(doc_ids) * 0.5:
                doc_groups: dict[str, List[Document]] = {}
                for d in candidates:
                    did = d.metadata.get("document_id", "")
                    doc_groups.setdefault(did, []).append(d)
                interleaved = []
                max_len = max(len(g) for g in doc_groups.values())
                for i in range(max_len):
                    for group in doc_groups.values():
                        if i < len(group):
                            interleaved.append(group[i])
                candidates = interleaved

        return candidates[: top_n]


def build_retriever(
    documents: List[Document],
    embedding_model: str = EMBEDDING_MODEL,
    hybrid_weights: tuple[float, float] = (0.7, 0.3),
    top_n: int = RERANK_FINAL_K,
    k_retrieve: int = RERANK_TOP_K,
) -> LangChainRetriever:
    """
    Build LangChain-native hybrid retriever with EnsembleRetriever and CrossEncoderReranker.

    Args:
        documents: List of LangChain Documents (from chunker).
        embedding_model: Ollama embedding model name.
        hybrid_weights: (vector_weight, bm25_weight) for EnsembleRetriever.
        top_n: Final number of docs after reranking.
        k_retrieve: Number of candidates before reranking.

    Returns:
        LangChainRetriever with invoke(vector_query, bm25_query, ...).
    """
    embeddings = OllamaEmbeddings(model=embedding_model)
    texts = [d.page_content for d in documents]
    metadatas = [d.metadata for d in documents]

    # Vector store (InMemoryVectorStore)
    vector_store = InMemoryVectorStore.from_texts(
        texts, embedding=embeddings, metadatas=metadatas
    )
    vector_retriever = vector_store.as_retriever(
        search_type="similarity", search_kwargs={"k": k_retrieve}
    )

    # BM25 retriever
    bm25_retriever = BM25Retriever.from_documents(documents)
    bm25_retriever.k = k_retrieve

    # Cross-encoder reranker (optional)
    compressor = None
    if _HAS_CROSS_ENCODER:
        try:
            cross_encoder = HuggingFaceCrossEncoder(
                model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"
            )
            compressor = CrossEncoderReranker(model=cross_encoder, top_n=top_n)
        except Exception as e:
            print(f"[Retriever] CrossEncoderReranker init failed: {e}. Using hybrid only.")

    return LangChainRetriever(
        vector_retriever=vector_retriever,
        bm25_retriever=bm25_retriever,
        compressor=compressor,
        hybrid_weights=hybrid_weights,
        k=top_n,
        k_retrieve=k_retrieve,
    )
