"""
Centralized configuration for the Multi-Agent RAG Legal Contract system.
Reads from environment variables with defaults; no hardcoded paths in core logic.
"""

import os
from pathlib import Path

# Base path: directory containing this config (RAG_BOT root)
_BASE_DIR = Path(__file__).resolve().parent

# Data directory: where contract .txt files are stored
DATA_DIR = Path(os.environ.get("RAG_DATA_DIR", _BASE_DIR / "data"))

# Embedding model (Ollama)
EMBEDDING_MODEL = os.environ.get("RAG_EMBEDDING_MODEL", "snowflake-arctic-embed")

# LLM model for all agents (via llm_handler.LocalAI)
LLM_MODEL = os.environ.get("RAG_LLM_MODEL", "llama3.1")

# Number of chunks to retrieve per query
TOP_K = int(os.environ.get("RAG_TOP_K", "6"))

# Conversation history: max number of prior turns to include in context
MAX_HISTORY_TURNS = int(os.environ.get("RAG_MAX_HISTORY_TURNS", "5"))

# Chunking: minimum characters per chunk (merge tiny sections)
CHUNK_MIN_CHARS = int(os.environ.get("RAG_CHUNK_MIN_CHARS", "50"))

# Chunking: max characters per chunk (~400 words); split long sections
CHUNK_MAX_CHARS = int(os.environ.get("RAG_CHUNK_MAX_CHARS", "2400"))

# Hybrid search: weight for combining vector and BM25 scores (0.0 = BM25 only, 1.0 = vector only)
HYBRID_SEARCH_ALPHA = float(os.environ.get("RAG_HYBRID_SEARCH_ALPHA", "0.7"))

# Re-ranking: number of candidates to retrieve before re-ranking (Stage 1: Recall)
RERANK_TOP_K = int(os.environ.get("RAG_RERANK_TOP_K", "20"))

# Re-ranking: final number of chunks after re-ranking (Stage 2: Precision)
# Defaults to TOP_K if not set, ensuring we return the configured number
RERANK_FINAL_K = int(os.environ.get("RAG_RERANK_FINAL_K", TOP_K))

# Hierarchical RAG: child chunk size for retrieval (smaller = more precise)
HIERARCHICAL_CHILD_MAX_CHARS = int(os.environ.get("RAG_HIERARCHICAL_CHILD_MAX_CHARS", "400"))
