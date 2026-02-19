"""
Console REPL for the Multi-Agent RAG Legal Contract system.
Supports multi-turn conversation; displays answer, references, and risk flags.
"""

from typing import List, Dict, Any

try:
    from config import MAX_HISTORY_TURNS
except ImportError:
    MAX_HISTORY_TURNS = 5


def format_references(references: List[Dict[str, Any]]) -> str:
    """Format references for display (e.g. [doc_id Section N: title])."""
    if not references:
        return "References: (none)"
    lines = []
    for r in references:
        doc = r.get("document_id", "")
        sec = r.get("section_number", "")
        title = r.get("section_title", "")
        lines.append(f"  [{doc}, Section {sec}]: {title}")
    return "References:\n" + "\n".join(lines)


def format_risks(risks: List[Dict[str, str]]) -> str:
    """Format risk flags for display."""
    if not risks:
        return "Risks: (none identified)"
    lines = [f"  - {r.get('label', '')} ({r.get('reference', '')})" for r in risks]
    return "Risks:\n" + "\n".join(lines)


def format_contradictions(contradictions: List[Dict[str, str]]) -> str:
    """Format contradiction flags for display."""
    if not contradictions:
        return "Contradictions: (none identified)"
    lines = []
    for c in contradictions:
        doc_a = c.get("document_a", "")
        doc_b = c.get("document_b", "")
        topic = c.get("topic", "")
        claim_a = c.get("claim_a", "")[:80]
        claim_b = c.get("claim_b", "")[:80]
        lines.append(f"  - [{topic}] {doc_a} vs {doc_b}:")
        lines.append(f"      A: {claim_a}...")
        lines.append(f"      B: {claim_b}...")
    return "Contradictions:\n" + "\n".join(lines)


def run_repl(run_pipeline_fn):
    """
    Run the interactive REPL. Accepts user queries, maintains conversation history,
    calls run_pipeline_fn(query, history), and prints answer, references, and risks.

    Args:
        run_pipeline_fn: Function(query: str, conversation_history: list) -> dict
            with keys answer, references, risks.
    """
    history: List[Dict[str, str]] = []

    print("Multi-Agent RAG: Legal Contract Q&A")
    print("Ask questions about the contracts. Type 'exit' or 'quit' to end.\n")

    while True:
        try:
            query = input("Query: ").strip()
        except EOFError:
            break
        if not query:
            continue
        if query.lower() in ("exit", "quit"):
            print("Goodbye.")
            break

        result = run_pipeline_fn(query, conversation_history=history)

        print("\n--- Answer ---")
        print(result.get("answer", ""))
        print("\n--- " + format_references(result.get("references", [])))
        print("\n--- " + format_risks(result.get("risks", [])))
        print("\n--- " + format_contradictions(result.get("contradictions", [])))
        print()

        # Append to history (bounded)
        history.append({"role": "user", "content": query})
        history.append({"role": "assistant", "content": result.get("answer", "")})
        if len(history) > MAX_HISTORY_TURNS * 2:
            history = history[-MAX_HISTORY_TURNS * 2:]
