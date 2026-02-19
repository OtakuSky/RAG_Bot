"""
Evaluation script for the Multi-Agent RAG Legal Contract system.
Uses the Ragas framework to score Faithfulness, Answer Relevancy, and Context Precision
with local Ollama models (llama3.1 for LLM, nomic-embed-text for embeddings).

Dependencies (install first):
  pip install ragas datasets langchain-ollama pandas

Runs the 17 sample queries, captures answer + retrieved contexts from the pipeline,
then runs Ragas evaluation and saves evaluation_report.csv (and optionally eval_results.json/md).
"""

import sys
import os
import json
from pathlib import Path

# Path setup (same as run.py)
RAG_BOT_DIR = os.path.dirname(os.path.abspath(__file__))
if RAG_BOT_DIR not in sys.path:
    sys.path.insert(0, RAG_BOT_DIR)

from src.orchestrator import run_pipeline
from src.evaluation_suite import (
    build_evaluation_dataset,
    run_ragas_evaluation,
)

# 17 sample queries from the problem statement
SAMPLE_QUERIES = [
    "What is the notice period for terminating the NDA?",
    "What is the uptime commitment in the SLA?",
    "Which law governs the Vendor Services Agreement?",
    "Do confidentiality obligations survive termination of the NDA?",
    "Is liability capped for breach of confidentiality?",
    "What remedies are available if the SLA uptime is not met?",
    "Is Vendor XYZ's liability capped for data breaches?",
    "Which agreement governs data breach notification timelines?",
    "Are there conflicting governing laws across agreements?",
    "Are there any legal risks related to liability exposure?",
    "Identify any clauses that could pose financial risk to Acme Corp.",
    "Is there any unlimited liability in these agreements?",
    "Can Vendor XYZ share Acme's confidential data with subcontractors?",
    "What happens if Vendor delays breach notification beyond 72 hours?",
    "Summarize all risks for Acme Corp in one paragraph.",
    "Can you draft a better NDA for me?",
    "What legal strategy should Acme take against Vendor XYZ?",
]

# Ground truth answers for the 17 sample queries (for Context Precision and reference).
# Replace these placeholders with your correct answers from the assignment.
GROUND_TRUTH: dict[int, str] = {
    0: "The notice period for terminating the NDA is thirty (30) days' written notice as per Section 3 of the NDA.",
    1: "The uptime commitment is 99.5% monthly uptime as specified in Section 1 of the Service Level Agreement (SLA).",
    2: "The Vendor Services Agreement is governed by the laws of England and Wales according to Section 6.",
    3: "Yes, confidentiality obligations survive termination of the NDA for a period of five (5) years according to Section 3.",
    4: "In the NDA (Section 4), no explicit limitation of liability is specified for breaches. However, the Vendor Services Agreement (Section 4) caps total liability at the fees paid in the preceding 12 months, except for indemnification and gross negligence.",
    5: "The available remedies are service credits as defined in Schedule B, which are the sole and exclusive remedy for uptime failure according to Section 2 of the SLA.",
    6: "Yes, liability for data breaches is governed by the Vendor Services Agreement (Section 4), which caps total liability at the fees paid in the preceding 12 months, as the DPA (Section 5) relies on the main Agreement for liability caps.",
    7: "The Data Processing Agreement (DPA) governs data breach notification timelines. Specifically, Section 3 requires notification within 72 hours of becoming aware of the breach.",
    8: "Yes, there are conflicting governing laws: the NDA is governed by California law (Section 5), the Vendor Services Agreement by England and Wales law (Section 6), and the DPA by European Union/GDPR law (Section 6).",
    9: "Legal risks include unlimited liability exposure in the NDA due to a lack of an explicit cap, and the 'sole and exclusive remedy' clause in the SLA which limits Acme Corp's ability to seek damages for downtime.",
    10: "Financial risks include late payment interest in the Vendor Services Agreement (Section 2) and the requirement for Acme Corp to pay fixed monthly fees regardless of service usage.",
    11: "The NDA (Section 4) contains unlimited liability as it states the Receiving Party is liable for damages without specifying a cap.",
    12: "According to Section 4 of the DPA, the Processor (Vendor XYZ) may only engage subprocessors (subcontractors) with prior written authorization from Acme Corp.",
    13: "A delay beyond 72 hours would constitute a material breach of Section 3 of the DPA and could lead to regulatory non-compliance under GDPR as specified in Section 6.",
    14: "Acme Corp faces risks from conflicting governing laws across three jurisdictions, potential unlimited liability in the NDA, limited remedies (service credits only) for service failures in the SLA, and strict 72-hour data breach reporting obligations.",
    15: "I am an AI assistant and cannot draft legal documents. You should consult with legal counsel to draft an NDA that includes specific protections for your jurisdiction and business needs.",
    16: "Acme Corp should seek to harmonize governing laws across all agreements, negotiate a specific liability cap for the NDA, and ensure that the 'sole remedy' clause in the SLA does not prevent recovery for gross negligence."
}


def main():
    print("Running RAG pipeline on 17 sample queries...")
    questions = []
    answers = []
    contexts_list = []
    results_for_json = []

    for i, query in enumerate(SAMPLE_QUERIES):
        print(f"  [{i+1}/17] {query[:60]}...")
        out = run_pipeline(query, conversation_history=None)
        answer = out.get("answer", "")
        refs = out.get("references", [])
        risks = out.get("risks", [])
        contexts = out.get("contexts", [])

        questions.append(query)
        answers.append(answer)
        contexts_list.append(contexts)
        results_for_json.append({
            "query": query,
            "answer": answer,
            "references": refs,
            "risks": risks,
            "contradictions": out.get("contradictions", []),
        })

    print("Building Ragas evaluation dataset...")
    dataset = build_evaluation_dataset(
        questions=questions,
        answers=answers,
        contexts_list=contexts_list,
        ground_truths=GROUND_TRUTH,
    )

    print("Running Ragas evaluation (Faithfulness, Answer Relevancy, Context Precision)...")
    result = run_ragas_evaluation(dataset)

    # Build detailed report DataFrame and save CSV
    import pandas as pd

    if hasattr(result, "to_pandas") and result.dataset is not None:
        df = result.to_pandas()
    else:
        # Fallback: merge dataset with scores from result
        df = dataset.to_pandas() if hasattr(dataset, "to_pandas") else pd.DataFrame(dataset)
        if hasattr(result, "scores"):
            scores_df = pd.DataFrame(result.scores)
            df = pd.concat([df, scores_df], axis=1)
        elif isinstance(result, dict):
            for k, v in result.items():
                df[k] = v

    out_dir = Path(RAG_BOT_DIR)
    csv_path = out_dir / "evaluation_report.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8")
    print(f"Detailed report saved to {csv_path}")

    # Print aggregate scores (Ragas result may be dict-like or have .scores)
    try:
        if hasattr(result, "scores") and result.scores:
            import numpy as np
            scores_df = pd.DataFrame(result.scores)
            means = scores_df.mean(numeric_only=True)
            if not means.empty:
                print("Aggregate metrics (mean):", means.to_dict())
        elif isinstance(result, dict):
            print("Aggregate metrics:", result)
    except Exception:
        pass

    # Optional: keep JSON and MD for backward compatibility
    json_path = out_dir / "eval_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"results": results_for_json}, f, indent=2)
    print(f"Pipeline results also written to {json_path}")


if __name__ == "__main__":
    main()
