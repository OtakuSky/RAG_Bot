"""
Hybrid embedding and vector store for legal contract chunks.
Combines semantic search (nomic-embed-text) with BM25 keyword search.
Includes cross-encoder re-ranking for improved precision.
Two-stage retrieval: Stage 1 (Recall) retrieves 20 candidates, Stage 2 (Precision) re-ranks to top 6.
"""

from typing import List, Dict, Any, Optional, Tuple
import numpy as np

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import OllamaEmbeddings

try:
    from config import EMBEDDING_MODEL, TOP_K, HYBRID_SEARCH_ALPHA, RERANK_TOP_K, RERANK_FINAL_K
except ImportError:
    EMBEDDING_MODEL = "snowflake-arctic-embed"
    TOP_K = 6
    HYBRID_SEARCH_ALPHA = 0.5  # 0.7 = 70% vector, 30% BM25
    RERANK_TOP_K = 20
    RERANK_FINAL_K = 6  # Defaults to TOP_K value

# BM25 for keyword search
try:
    from rank_bm25 import BM25Okapi
    BM25_AVAILABLE = True
except ImportError:
    BM25_AVAILABLE = False

# Cross-encoder for re-ranking (lazy loaded)
try:
    from sentence_transformers import CrossEncoder
    CROSS_ENCODER_AVAILABLE = True
except ImportError:
    CROSS_ENCODER_AVAILABLE = False


class HybridVectorStore:
    """
    Combines vector search (semantic) with BM25 (keyword) search.
    Supports cross-encoder re-ranking for improved precision.
    Two-stage retrieval: Stage 1 (recall) → Stage 2 (precision via re-ranking).
    """
    
    def __init__(
        self,
        chunks: List[Dict[str, Any]],
        embedding_model: str = EMBEDDING_MODEL,
        hybrid_alpha: float = HYBRID_SEARCH_ALPHA,
    ):
        """
        Initialize hybrid search store.
        
        Args:
            chunks: List of chunk dicts with text, document_id, section_number, section_title.
            embedding_model: Ollama embedding model name.
            hybrid_alpha: Weight for vector search (1.0 = vector only, 0.0 = BM25 only).
        """
        self.chunks = chunks
        self.hybrid_alpha = hybrid_alpha
        self._cross_encoder = None  # Lazy loaded
        
        # Build vector store
        embeddings = OllamaEmbeddings(model=embedding_model)
        docs = [
            Document(
                page_content=c["text"],
                metadata={
                    "document_id": c.get("document_id", ""),
                    "section_number": c.get("section_number", ""),
                    "section_title": c.get("section_title", ""),
                    "parent_text": c.get("parent_text", ""),  # For hierarchical RAG
                    "chunk_type": c.get("chunk_type", "child"),  # "parent" or "child"
                },
            )
            for c in chunks
        ]
        texts = [d.page_content for d in docs]
        metadatas = [d.metadata for d in docs]
        self.vector_store = InMemoryVectorStore.from_texts(
            texts,
            embedding=embeddings,
            metadatas=metadatas,
        )
        
        # Build BM25 index
        if BM25_AVAILABLE:
            # Tokenize texts for BM25 (simple whitespace + lowercase)
            tokenized_texts = [self._tokenize(text) for text in texts]
            self.bm25 = BM25Okapi(tokenized_texts)
        else:
            self.bm25 = None
            print("Warning: rank-bm25 not installed. BM25 search disabled. Install with: pip install rank-bm25")
    
    def _get_cross_encoder(self):
        """Lazy load cross-encoder model on first use."""
        if self._cross_encoder is not None:
            return self._cross_encoder
        
        if not CROSS_ENCODER_AVAILABLE:
            return None
        
        try:
            print("Loading cross-encoder re-ranker (cross-encoder/ms-marco-MiniLM-L-6-v2)...")
            self._cross_encoder = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
            print("Cross-encoder loaded successfully.")
            return self._cross_encoder
        except Exception as e:
            print(f"Warning: Could not load cross-encoder model: {e}")
            print("Falling back to vector-only retrieval.")
            return None
    
    def _tokenize(self, text: str) -> List[str]:
        """Simple tokenization for BM25 (lowercase, split on whitespace/punctuation)."""
        import re
        # Lowercase and split on non-word characters
        tokens = re.findall(r'\b\w+\b', text.lower())
        return tokens
    
    def hybrid_search(
        self,
        query: str,
        k: int = TOP_K,
        rerank: bool = True,
        document_id_filter: Optional[str] = None,
        preserve_diversity: bool = False,
        vector_query: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Perform hybrid search (vector + BM25) with two-stage retrieval and optional metadata filtering.
        Supports HyDE: pass vector_query for semantic search (e.g., hypothetical answer); query used for BM25.
        
        Stage 1 (Recall): Retrieve top RERANK_TOP_K candidates using hybrid search.
        Stage 2 (Precision): Re-rank with cross-encoder and return top k chunks.
        
        Args:
            query: Search query string (used for BM25 and cross-encoder rerank).
            k: Final number of chunks to return (after re-ranking).
            rerank: Whether to use cross-encoder re-ranking.
            document_id_filter: Optional document_id to filter/prioritize (e.g., "nda_acme_vendor").
            preserve_diversity: If True, ensure chunks from different documents in top results (for cross_document queries).
            vector_query: Optional text for vector/semantic search (HyDE). If provided, used instead of query for similarity_search.
        
        Returns:
            List of chunk dicts with text, document_id, section_number, section_title, parent_text.
        """
        # Stage 1: Recall - Retrieve broad set of candidates
        recall_k = RERANK_TOP_K if rerank else k
        vec_query = vector_query if vector_query else query

        # Get all documents from vector store for scoring (use vec_query for semantic/HyDE)
        all_docs = self.vector_store.similarity_search(vec_query, k=min(recall_k * 2, len(self.chunks)))
        
        # Create mapping: text -> Document for quick lookup
        text_to_doc = {doc.page_content: doc for doc in all_docs}
        text_to_rank = {doc.page_content: rank for rank, doc in enumerate(all_docs)}
        
        # BM25 search - get scores for all chunks
        if self.bm25:
            tokenized_query = self._tokenize(query)
            bm25_scores_all = self.bm25.get_scores(tokenized_query)
            # Normalize BM25 scores to [0, 1] range
            if len(bm25_scores_all) > 0 and max(bm25_scores_all) > 0:
                bm25_scores_all = bm25_scores_all / max(bm25_scores_all)
        else:
            bm25_scores_all = np.zeros(len(self.chunks))
        
        # Score all chunks with hybrid approach
        scored_docs = []
        for idx, chunk in enumerate(self.chunks):
            chunk_text = chunk["text"]
            doc_id = chunk.get("document_id", "")
            
            # Metadata-aware filtering: boost or filter by document_id
            doc_filter_boost = 1.0
            if document_id_filter:
                if doc_id == document_id_filter:
                    doc_filter_boost = 2.0  # Boost matching documents
                else:
                    # For strict filtering, skip non-matching (but we'll use boosting for flexibility)
                    pass
            
            # Vector score: based on rank in similarity search (lower rank = higher score)
            if chunk_text in text_to_rank:
                rank = text_to_rank[chunk_text]
                vector_score = 1.0 / (1.0 + rank)  # Normalize: rank 0 -> 1.0, rank 1 -> 0.5, etc.
            else:
                vector_score = 0.0
            
            # BM25 score
            bm25_score = bm25_scores_all[idx] if idx < len(bm25_scores_all) else 0.0
            
            # Combine scores with document filter boost
            combined_score = (self.hybrid_alpha * vector_score + (1.0 - self.hybrid_alpha) * bm25_score) * doc_filter_boost
            
            # Get Document object
            if chunk_text in text_to_doc:
                scored_docs.append((combined_score, text_to_doc[chunk_text]))
        
        # Sort by combined score (descending)
        scored_docs.sort(key=lambda x: x[0], reverse=True)
        candidate_docs = [doc for score, doc in scored_docs[:recall_k]]
        
        # Log pre-rerank document IDs for debugging
        pre_rerank_doc_ids = [doc.metadata.get("document_id", "") for doc in candidate_docs[:k]]
        print(f"[Retrieval] Pre-Rerank Top {k} Document IDs: {pre_rerank_doc_ids}")
        
        # Stage 2: Precision - Re-rank with cross-encoder if enabled
        if rerank and len(candidate_docs) > k:
            try:
                cross_encoder = self._get_cross_encoder()
                if cross_encoder:
                    reranked_docs = self._rerank(query, candidate_docs, preserve_diversity=preserve_diversity)
                    final_k = min(k, RERANK_FINAL_K)  # Use configured final K
                    final_docs = reranked_docs[:final_k]
                    
                    # Log post-rerank document IDs for debugging
                    post_rerank_doc_ids = [doc.metadata.get("document_id", "") for doc in final_docs]
                    print(f"[Retrieval] Post-Rerank Top {final_k} Document IDs: {post_rerank_doc_ids}")
                else:
                    # Fallback: use original candidates
                    final_docs = candidate_docs[:k]
                    print("[Retrieval] Cross-encoder unavailable, using vector-only results.")
            except Exception as e:
                # Error handling: fallback gracefully
                print(f"[Retrieval] Re-ranking failed: {e}. Falling back to vector-only results.")
                final_docs = candidate_docs[:k]
        else:
            final_docs = candidate_docs[:k]
        
        # Convert to chunk dicts
        return self._docs_to_chunks(final_docs)
    
    def _rerank(
        self,
        query: str,
        docs: List[Document],
        preserve_diversity: bool = False,
    ) -> List[Document]:
        """
        Re-rank documents using cross-encoder.
        
        Args:
            query: Search query.
            docs: List of candidate documents.
            preserve_diversity: If True, ensure chunks from different documents in top results.
        
        Returns:
            Re-ranked list of documents.
        """
        cross_encoder = self._get_cross_encoder()
        if not cross_encoder:
            return docs
        
        # Prepare pairs: (query, document_text)
        pairs = [[query, doc.page_content] for doc in docs]
        
        # Get relevance scores
        scores = cross_encoder.predict(pairs)
        
        # Sort by score (higher = more relevant)
        scored_docs = list(zip(scores, docs))
        scored_docs.sort(key=lambda x: x[0], reverse=True)
        
        if preserve_diversity:
            # Ensure diversity: don't let one document dominate top results
            # Strategy: interleave documents when possible
            reranked = []
            doc_counts = {}
            for score, doc in scored_docs:
                doc_id = doc.metadata.get("document_id", "")
                doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
                reranked.append((score, doc))
            
            # If one document dominates (>50% of top results), interleave
            if len(reranked) > 0:
                top_k = min(len(reranked), RERANK_FINAL_K)
                top_docs = reranked[:top_k]
                top_doc_ids = [doc.metadata.get("document_id", "") for _, doc in top_docs]
                unique_docs = len(set(top_doc_ids))
                
                if unique_docs < len(top_docs) * 0.5:  # Less than 50% unique
                    # Interleave: take best from each document
                    doc_groups = {}
                    for score, doc in reranked:
                        doc_id = doc.metadata.get("document_id", "")
                        if doc_id not in doc_groups:
                            doc_groups[doc_id] = []
                        doc_groups[doc_id].append((score, doc))
                    
                    # Round-robin interleaving
                    interleaved = []
                    max_per_doc = max(len(group) for group in doc_groups.values())
                    for i in range(max_per_doc):
                        for doc_id, group in doc_groups.items():
                            if i < len(group):
                                interleaved.append(group[i])
                    
                    # Sort interleaved by score and take top k
                    interleaved.sort(key=lambda x: x[0], reverse=True)
                    return [doc for _, doc in interleaved[:top_k]]
        
        return [doc for _, doc in scored_docs]
    
    def _docs_to_chunks(self, docs: List[Document]) -> List[Dict[str, Any]]:
        """Convert Document objects to chunk dicts."""
        chunks = []
        for doc in docs:
            chunks.append({
                "text": doc.page_content,
                "document_id": doc.metadata.get("document_id", ""),
                "section_number": doc.metadata.get("section_number", ""),
                "section_title": doc.metadata.get("section_title", ""),
                "parent_text": doc.metadata.get("parent_text", ""),
                "chunk_type": doc.metadata.get("chunk_type", "child"),
            })
        return chunks


# Backward compatibility: build_store returns HybridVectorStore
def build_store(chunks: List[Dict[str, Any]]) -> HybridVectorStore:
    """
    Build a hybrid vector store (vector + BM25) from chunk dicts.
    
    Args:
        chunks: List of chunk dicts from chunker.chunk_all_documents.
    
    Returns:
        HybridVectorStore ready for hybrid_search.
    """
    return HybridVectorStore(chunks)


def search(
    store: HybridVectorStore,
    query: str,
    k: Optional[int] = None,
    rerank: bool = True,
    document_id_filter: Optional[str] = None,
    preserve_diversity: bool = False,
    vector_query: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Run hybrid search (vector + BM25) with two-stage retrieval and optional metadata filtering.
    Supports HyDE: pass vector_query for semantic search (e.g., hypothetical answer).
    
    Args:
        store: HybridVectorStore from build_store.
        query: User or refined query string (used for BM25 and rerank).
        k: Number of chunks to return; defaults to config TOP_K.
        rerank: Whether to use cross-encoder re-ranking.
        document_id_filter: Optional document_id to filter/prioritize (e.g., "nda_acme_vendor").
        preserve_diversity: If True, ensure chunks from different documents in top results.
        vector_query: Optional text for vector/semantic search (HyDE).
    
    Returns:
        List of dicts with keys: text, document_id, section_number, section_title, parent_text, chunk_type.
    """
    if k is None:
        k = TOP_K
    return store.hybrid_search(
        query,
        k=k,
        rerank=rerank,
        document_id_filter=document_id_filter,
        preserve_diversity=preserve_diversity,
        vector_query=vector_query,
    )
