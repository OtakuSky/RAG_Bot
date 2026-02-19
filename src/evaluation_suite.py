"""
Ragas-based evaluation suite for the Multi-Agent RAG Legal Contract system.
Uses local Ollama (ChatOllama + OllamaEmbeddings) wrapped for Ragas to compute
Faithfulness, Answer Relevancy, and Context Precision.
"""

from typing import List, Dict, Any, Optional

# LangChain Ollama
from langchain_ollama import ChatOllama, OllamaEmbeddings

# Ragas: wrap LangChain models so Ragas can use them as judges
from ragas.llms import LangchainLLMWrapper
from ragas import evaluate

try:
    from ragas.embeddings import LangchainEmbeddingsWrapper
except ImportError:
    LangchainEmbeddingsWrapper = None  # some versions accept raw LangChain embeddings

try:
    from ragas.metrics import Faithfulness, AnswerRelevancy, ContextPrecision
except ImportError:
    try:
        from ragas.metrics.collections import Faithfulness, AnswerRelevancy, ContextPrecision
    except ImportError:
        Faithfulness = AnswerRelevancy = ContextPrecision = None

try:
    from config import LLM_MODEL, EMBEDDING_MODEL
except ImportError:
    LLM_MODEL = "llama3.1"
    EMBEDDING_MODEL = "snowflake-arctic-embed"


def get_ragas_llm(model_name: Optional[str] = None):
    """ChatOllama wrapped for Ragas (LLM-as-judge)."""
    name = model_name or LLM_MODEL
    llm = ChatOllama(model=name, temperature=0.0)
    return LangchainLLMWrapper(llm)


def get_ragas_embeddings(model_name: Optional[str] = None):
    """OllamaEmbeddings wrapped for Ragas (e.g. Answer Relevancy), or raw if wrapper not available."""
    name = model_name or EMBEDDING_MODEL
    emb = OllamaEmbeddings(model=name)
    if LangchainEmbeddingsWrapper is not None:
        return LangchainEmbeddingsWrapper(emb)
    return emb


def build_evaluation_dataset(
    questions: List[str],
    answers: List[str],
    contexts_list: List[List[str]],
    ground_truths: Optional[Dict[int, str]] = None,
):
    """
    Build a Ragas-compatible dataset from pipeline outputs.

    Args:
        questions: List of user queries.
        answers: List of synthesis agent answers.
        contexts_list: List of lists of retrieved chunk texts per query.
        ground_truths: Optional dict mapping query index -> reference answer.
                       If provided, Context Precision can use reference; otherwise
                       we still run Faithfulness and Answer Relevancy.

    Returns:
        HuggingFace Dataset with columns expected by Ragas (question, answer, contexts, ground_truth).
    """
    from datasets import Dataset

    # Ragas expects ground_truth per sample; use empty string if not provided
    n = len(questions)
    ground_truth_list = [
        (ground_truths.get(i, "") if ground_truths else "")
        for i in range(n)
    ]

    return Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts_list,
        "ground_truth": ground_truth_list,
    })


def run_ragas_evaluation(
    dataset: "Dataset",
    llm_model: Optional[str] = None,
    embedding_model: Optional[str] = None,
    metrics: Optional[List] = None,
) -> Dict[str, Any]:
    """
    Run Ragas evaluate() with local Ollama LLM and embeddings.

    Args:
        dataset: Dataset with question, answer, contexts, ground_truth.
        llm_model: Ollama model for Ragas judges (default: config LLM_MODEL).
        embedding_model: Ollama embedding model (default: config EMBEDDING_MODEL).
        metrics: List of Ragas metrics; default Faithfulness, AnswerRelevancy, ContextPrecision.

    Returns:
        Evaluation result (scores dict + per-sample scores if available).
    """
    evaluator_llm = get_ragas_llm(llm_model)
    embeddings = get_ragas_embeddings(embedding_model)

    if metrics is None:
        if Faithfulness is None or AnswerRelevancy is None or ContextPrecision is None:
            raise ImportError(
                "Ragas metrics not found. Install ragas and ensure Faithfulness, AnswerRelevancy, ContextPrecision are available from ragas.metrics or ragas.metrics.collections."
            )
        metrics = [
            Faithfulness(),
            AnswerRelevancy(),
            ContextPrecision(),
        ]

    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=evaluator_llm,
        embeddings=embeddings,
        show_progress=True,
    )

    return result
