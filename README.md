# Multi-Agent RAG System for Legal Contract Analysis

A console-based RAG system for querying and analyzing legal contracts in natural language.

**Table of Contents**

1. [Problem Overview](#1-problem-overview)
2. [Architecture Explanation](#2-architecture-explanation)
3. [Setup Instructions](#3-setup-instructions)
4. [How to Run the Console App](#4-how-to-run-the-console-app)
5. [Design Choices and Trade-offs](#5-design-choices-and-trade-offs)
6. [Known Limitations](#6-known-limitations)

---

## 1. Problem Overview

Users need to ask questions about legal contracts (NDAs, DPAs, vendor agreements, service agreements) in plain English and receive **grounded, cited answers** with **risk indicators**. The system must:

- Support **multi-turn conversation** (follow-up questions, clarifications)
- Return answers backed by specific document sections
- Surface legal risks (liability, termination, confidentiality, indemnification, compliance)
- Identify contradictions across documents

The corpus includes four sample contracts. The system answers only from provided documents—it does not draft contracts or give formal legal advice.

---

## 2. Architecture Explanation

The system uses a **multi-agent pipeline** with clear separation of responsibilities:

1. **Query Understanding Agent** – Classifies intent (factual / risk / cross-document / summarization), extracts target document, refines the query (BM25 + HyDE) for retrieval.
2. **Retrieval** – Hybrid search (vector + BM25), HyDE for semantic search, cross-encoder re-ranking, optional document filtering. Returns top-k chunks with parent context for hierarchical RAG.
3. **Answer Synthesis Agent** – Produces an answer using only the retrieved context and cites document/section for each claim.
4. **Hallucination Grader (CRAG)** – Verifies claims against retrieved text; on hallucination, triggers one retry with a refined query.
5. **Risk Flagging Agent** – Identifies legal risks (liability, termination, confidentiality, indemnification, compliance) with references.
6. **Contradiction Detection Agent** – Finds pairwise conflicts across documents (e.g., different retention periods).

### Pipeline Flow (ASCII – visible in all viewers)

```
  User Query + Conversation History
            |
            v
  +---------------------------+
  | Query Understanding Agent |
  | intent, target_doc,       |
  | refined_query, HyDE       |
  +---------------------------+
            |
            v
  +---------------------------+
  | Retrieval                 |
  | Vector Store (HyDE) + BM25|
  | + Cross-encoder re-rank   |
  +---------------------------+
            |
            v
  +---------------------------+
  | Answer Synthesis Agent    |
  +---------------------------+
            |
            v
  +---------------------------+
  | Hallucination Grader      |----(if hallucination)----> retry retrieval
  +---------------------------+
            |
            v
  +---------------------------+
  | Risk + Contradiction      |
  +---------------------------+
            |
            v
  Answer | References | Risks | Contradictions
```

### Mermaid Diagram (GitHub, etc.)

```mermaid
flowchart TB
  subgraph Input
    U[User Query]
    H[Conversation History]
  end
  subgraph Pipeline
    QA[Query Understanding Agent]
    RET[Retrieval: Vector + BM25 + Rerank]
    SYN[Answer Synthesis Agent]
    HG[Hallucination Grader]
    RF[Risk + Contradiction]
  end
  subgraph Store
    VS[Vector Store]
  end
  U --> QA
  H --> QA
  QA --> RET
  RET --> VS
  VS --> RET
  RET --> SYN
  SYN --> HG
  HG -->|OK| RF
  HG -->|retry| RET
  RF --> OUT[Answer, Refs, Risks, Contradictions]
```

All LLM calls go through **src.llm_handler.LocalAI** (Ollama). No other LLM client is used.

---

## 3. Setup Instructions

### Prerequisites

- **Python 3.10+**
- **Ollama** installed and running ([ollama.com](https://ollama.com))
- Contract data in `data/` (four `.txt` files: NDA, DPA, Vendor Services Agreement, SLA)

### Install dependencies

From the `RAG_BOT` directory (or use the repo's virtualenv, e.g. `TEST\.venv`, if you have one):

```bash
pip install -r requirements.txt
```

Pull the required Ollama models:

```bash
ollama pull nomic-embed-text
ollama pull snowflake-arctic-embed
ollama pull llama3.1
```

(Or use another LLM model and set `RAG_LLM_MODEL`; see Configuration.)

### Configuration

Optional environment variables (defaults in parentheses):

| Variable | Description |
|----------|-------------|
| `RAG_DATA_DIR` | Path to folder containing contract `.txt` files (default: `./data`) |
| `RAG_EMBEDDING_MODEL` | Ollama embedding model (default: `nomic-embed-text`) |
| `RAG_LLM_MODEL` | LLM for all agents (default: `llama3.1`) |
| `RAG_TOP_K` | Number of chunks to retrieve per query (default: `6`) |
| `RAG_MAX_HISTORY_TURNS` | Max conversation turns kept for context (default: `5`) |
| `RAG_HYBRID_SEARCH_ALPHA` | Hybrid search weight: 0.0 = BM25 only, 1.0 = vector only (default: `0.7`) |
| `RAG_RERANK_TOP_K` | Number of candidates before re-ranking (default: `20`) |
| `RAG_RERANK_FINAL_K` | Final number of chunks after re-ranking (default: same as `RAG_TOP_K`) |
| `RAG_HIERARCHICAL_CHILD_MAX_CHARS` | Max size for child chunks in hierarchical RAG (default: `400`) |

---

## 4. How to Run the Console App

From the **RAG_BOT** project directory (so that `config` and `data/` resolve correctly):

```bash
python run.py
```

If you are in a parent directory:

```bash
cd TEST/RAG_BOT
python run.py
```

The console starts an interactive REPL. Type natural language questions about the contracts. Type `exit` or `quit` to end.

**Output per query:**

- **Answer** – Grounded response with inline citations
- **References** – Document and section for each cited excerpt
- **Risks** – Any identified legal risks with clause references
- **Contradictions** – Pairwise conflicts across documents (if any)

---

### Evaluation (Optional)

Evaluation uses the **Ragas** framework with local Ollama models to score **Faithfulness**, **Answer Relevancy**, and **Context Precision**. Install extra dependencies first:

```bash
pip install ragas datasets langchain-ollama pandas rank-bm25 sentence-transformers numpy
```

Then run the 17 sample queries and generate the detailed report:

```bash
cd TEST/RAG_BOT
python eval_rag.py
```

This will:

1. Run the full pipeline (Query Understanding → Retrieval → Synthesis → Risk) for each of the 17 sample queries.
2. Collect for each: `question`, `answer`, `contexts` (retrieved chunks), and optional `ground_truth`.
3. Run Ragas evaluation using `src/evaluation_suite.py` (ChatOllama + OllamaEmbeddings wrapped for Ragas).
4. Save **`evaluation_report.csv`** with per-query scores and optionally `eval_results.json`.

**Ground truth:** Edit the `GROUND_TRUTH` dictionary in `eval_rag.py` to add or correct reference answers for the 17 queries; this improves Context Precision and allows reference-based metrics.

---

## 5. Design Choices and Trade-offs

- **Chunking**: Section/clause-based (split on `N. Title`). Keeps legal clauses intact and improves retrieval for questions like “notice period” or “governing law.”
- **Embedding**: Ollama `nomic-embed-text` for local, reproducible semantic search without API keys.
- **LLM**: Single entry point via `llm_handler.LocalAI`; temperature 0 and seed 42 for determinism. One model used for all agents (configurable).
- **Retrieval**: **Hybrid search** combining:
  - **Vector search** (semantic similarity via embeddings) - 70% weight
  - **BM25** (keyword matching) - 30% weight
  - **Cross-encoder re-ranking**: Retrieve top 20 candidates, re-rank with `cross-encoder/ms-marco-MiniLM-L-6-v2`, return top 5
  - This ensures exact matches (e.g., "Section 4.2") are found even if semantically similar to other sections
- **Hierarchical RAG**: Child chunks retrieved for precision, but parent section text provided to LLM for full context
- **Agents**: Six LLM agents (query, synthesis, hallucination grader, risk, contradiction) plus retrieval. No tool-calling; each step is one well-prompted call for simplicity and auditability.
- **Conversation history**: Console stores up to 5 turns (10 messages); agents use the last 4 messages for context.

### Advanced Features

### Hybrid Search (Vector + BM25)
Combines semantic search (embeddings) with keyword search (BM25) for better retrieval:
- **Vector search**: Finds semantically similar content (e.g., "termination period" matches "notice period")
- **BM25**: Finds exact keyword matches (e.g., "Section 4.2" finds that exact section)
- **Weight**: Configurable via `RAG_HYBRID_SEARCH_ALPHA` (default: 0.7 = 70% vector, 30% BM25)

### Cross-Encoder Re-ranking
Two-stage retrieval for improved precision:
1. Retrieve top 20 candidates using hybrid search
2. Re-rank with cross-encoder model (`cross-encoder/ms-marco-MiniLM-L-6-v2`)
3. Return top 5 most relevant chunks
- Configurable via `RAG_RERANK_TOP_K` (candidates) and `RAG_RERANK_FINAL_K` (final results)

### Hierarchical RAG
Parent-child chunk structure:
- **Child chunks**: Small (400 chars) for precise retrieval
- **Parent chunks**: Full sections for complete legal context
- **Flow**: Retrieve child chunks → provide parent context to LLM
- Ensures precise retrieval while maintaining full legal context

### Self-Correction Loop (CRAG)
Hallucination Grader agent checks if every claim in the answer is explicitly backed by retrieved text:
- **Grade**: Verifies each factual claim against the excerpts
- **If hallucination detected**: Triggers second retrieval with a modified query (suggested by the grader)
- **Max 1 retry** to avoid infinite loops
- Improves answer faithfulness before showing to the user

### Contradiction Detection Agent
Identifies pairwise contradictions across documents (e.g., NDA says "confidential forever" while DPA says "delete after 3 years"):
- **Input**: Retrieved chunks from multiple agreements
- **Output**: List of contradictions with document_a, document_b, claim_a, claim_b, topic
- **Focus**: Confidentiality duration, retention, governing law, liability, termination, data handling

---

## 6. Known Limitations

- **Evaluation**: No gold standard labels; metrics are citation presence and keyword relevance on a small query set. Suited for regression and sanity checks, not full correctness scoring.
- **Corpus**: Only four sample contracts; scaling to large document sets would require persistence (e.g. a real vector DB).
- **Conversation context**: Agents receive only the last x messages (2 turns) per query, even though the console stores up to 5 turns.
- **Out of scope**: The system does not draft new contracts or give formal legal advice; it only answers from the provided documents.
- Only support for txt input files
- **No User Query Filteration** : It does not check foor any jail breaking, prompt injection attempts. Assumes questions asked is related to teh documents


The Final Presentation Story (3-Step Evolution)
1. Phase 1: The Baseline Bottleneck

"Initial baseline using standard flat chunking and general-purpose nomic embeddings resulted in a Context Precision bottleneck (0.49). The vector model struggled to differentiate between similar boilerplate clauses across different legal contracts."

2. Phase 2: Agentic Reasoning (The Logic Upgrade)

"First upgraded the system's logic by replacing hardcoded routing with an LLM-driven Query Agent. By using strict XML-structured prompts and generating hypothetical legal clauses (HyDE) to search by intent, I saw a massive jump in Answer Relevancy."

3. Phase 3: Data & Engine Polish (The Final Upgrade)

To solve the precision bottleneck, I implemented final architectural change: Sliding-Window Overlap Chunking combined with snowflake-arctic-embed. By preserving paragraph context and using an enterprise-optimized embedding model, i drove Context Precision up past 0.61 and finalized our Answer Relevancy at an outstanding 0.86.

