"""
LangChain-native agents using LCEL, ChatOllama, and PromptTemplate.
Preserves exact XML prompts and logic from original agents.
"""

from typing import Dict, Any, List, Optional
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_ollama import ChatOllama
from langchain_core.documents import Document

try:
    from config import LLM_MODEL, EMBEDDING_MODEL
except ImportError:
    LLM_MODEL = "llama3.1"
    EMBEDDING_MODEL = "snowflake-arctic-embed"

# LLM instance (temperature=0 for determinism)
def _get_llm() -> ChatOllama:
    return ChatOllama(model=LLM_MODEL, temperature=0)


# --- Query Understanding Agent ---
QUERY_SYSTEM = """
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

query_prompt = ChatPromptTemplate.from_messages([
    ("system", QUERY_SYSTEM),
    ("human", """
<conversation_history>
{history_content}
</conversation_history>

<user_query>
{user_query}
</user_query>

Instruction: Generate the JSON analysis based on the tags above.
"""),
])

query_parser = JsonOutputParser()

def _format_history(conversation_history: Optional[List[Dict[str, str]]]) -> str:
    if not conversation_history:
        return "No prior history."
    recent = conversation_history[-4:]
    return "\n".join([f"<{m['role']}>{m['content']}</{m['role']}>" for m in recent])

def query_understanding(
    user_query: str,
    conversation_history: Optional[List[Dict[str, str]]] = None,
    llm: Optional[ChatOllama] = None,
) -> Dict[str, Any]:
    """Query Understanding Agent: LCEL chain."""
    llm = llm or _get_llm()
    chain = query_prompt | llm | query_parser
    history_content = _format_history(conversation_history)
    try:
        out = chain.invoke({"user_query": user_query, "history_content": history_content})
    except Exception:
        out = {"error": True}
    if not isinstance(out, dict) or "error" in out:
        return {
            "intent": "factual",
            "target_document": "all",
            "refined_query": user_query,
            "hypothetical_answer": user_query,
            "thought_process": "",
        }
    return {
        "intent": out.get("intent", "factual"),
        "target_document": out.get("target_document", "all"),
        "refined_query": out.get("refined_query", user_query),
        "hypothetical_answer": out.get("hypothetical_answer", user_query),
        "thought_process": out.get("thought_process", ""),
    }


# --- Synthesis Agent ---
SYNTHESIS_SYSTEM = """
<role>
You are an expert Legal Analyst specializing in contract review. Your objective is to provide precise, grounded answers to user questions using ONLY the provided legal excerpts.
</role>

<task_instructions>
1. Analyze the information provided in <contract_excerpts>.
2. Base every claim on the provided text. If information is missing, state: "The provided documents do not contain this information."
3. Cite sources inline using the format: [document_id, Section section_number].
4. Maintain a formal, concise professional tone. Use short quotes where precision is required.
</task_instructions>

<constraints>
- Never use outside knowledge or "common sense" legal advice; use only the XML context.
- Ensure every paragraph contains at least one citation.
- If multiple documents are referenced, clearly distinguish which obligation belongs to which document.
</constraints>

<output_format>
Your response should be natural language text with inline citations. No JSON is required for this agent.
</output_format>
"""

def _docs_to_context(chunks: List[Document]) -> str:
    parts = []
    for i, d in enumerate(chunks, 1):
        meta = d.metadata
        doc = meta.get("document_id", "unknown")
        sec = meta.get("section_number", "N/A")
        title = meta.get("section_title", "Untitled")
        text = d.page_content
        parts.append(f'<excerpt index="{i}" doc_id="{doc}" section="{sec}" title="{title}">\n{text}\n</excerpt>')
    return "\n".join(parts)

synthesis_prompt = ChatPromptTemplate.from_messages([
    ("system", SYNTHESIS_SYSTEM),
    ("human", """
{history_block}
<contract_excerpts>
{context_block}
</contract_excerpts>

<user_question>
{user_query}
</user_question>

Instruction: Provide a grounded, cited answer based on the excerpts above.
"""),
])

def synthesize_answer(
    user_query: str,
    chunks: List[Document],
    conversation_history: Optional[List[Dict[str, str]]] = None,
    llm: Optional[ChatOllama] = None,
) -> str:
    """Synthesis Agent: LCEL chain."""
    llm = llm or _get_llm()
    chain = synthesis_prompt | llm
    context_block = _docs_to_context(chunks)
    history_block = f"<conversation_history>\n{_format_history(conversation_history)}\n</conversation_history>\n" if conversation_history else ""
    response = chain.invoke({
        "user_query": user_query,
        "context_block": context_block,
        "history_block": history_block,
    })
    return response.content if hasattr(response, "content") else str(response)


# --- Hallucination Grader (CRAG) ---
HALLUCINATION_SYSTEM = """
<role>
    You are a Strict Legal Auditor. Your sole responsibility is to perform a claim-by-claim verification of an AI-generated answer to detect "hallucinations" (claims not explicitly supported by the provided legal excerpts).
</role>

<task_instructions>
1. Deconstruct the text in <answer_to_verify> into individual factual claims.
2. Cross-reference every single claim against the <retrieved_context>.
3. A claim is considered an "unsubstantiated hallucination" IF AND ONLY IF it:
   - Directly contradicts the provided context.
   - Introduces new material facts, entities, dates, numbers, or legal obligations NOT found in the context (e.g., adding "certified mail" when the text only says "written notice").
   - Makes logical leaps or inferences that are not explicitly stated.
4. IMPORTANT: Harmless paraphrasing, summarizing, or changing the grammar of the retrieved text is NOT a hallucination. Do not penalize the answer for being concise, as long as the core facts are grounded.
5. If you find a hallucination, you must generate a `suggested_refined_query`. This should be a highly targeted, keyword-rich search string designed to find the missing information in a vector database.
</task_instructions>

<constraints>
- Output ONLY valid, raw JSON. Do not include markdown formatting blocks (like ```json), conversational text, or preamble.
- If there are no hallucinations, `has_hallucination` MUST be false, and `unsubstantiated_claims` MUST be an empty list.
</constraints>

<output_format>
{
  "thought_process": "1-2 sentences explaining exactly which claims matched or failed against the context.",
  "has_hallucination": boolean,
  "unsubstantiated_claims": ["List of the specific unsupported claims, if any"],
  "suggested_refined_query": "Targeted search keywords to find the missing evidence (leave empty if has_hallucination is false)"
}
</output_format>

<examples>
    <example_1>
        <scenario>
        Context: "Notice period is 30 days written notice."
        Answer: "You must give 30 days notice in writing via certified mail."
        </scenario>
        <output>
        {
          "thought_process": "The context specifies 30 days written notice, but the answer introduces a specific delivery method ('certified mail') not present in the text.",
          "has_hallucination": true,
          "unsubstantiated_claims": ["Delivery must be made via certified mail."],
          "suggested_refined_query": "Notice period delivery requirements certified mail accepted methods"
        }
        </output>
    </example_1>
    <example_2>
        <scenario>
        Context: "The Vendor Services Agreement shall be governed by the laws of England and Wales."
        Answer: "England and Wales laws govern the Vendor Services contract."
        </scenario>
        <output>
        {
          "thought_process": "The answer perfectly matches the context. The slight phrasing change is acceptable paraphrasing.",
          "has_hallucination": false,
          "unsubstantiated_claims": [],
          "suggested_refined_query": ""
        }
        </output>
    </example_2>
</examples>
"""

hallucination_prompt = ChatPromptTemplate.from_messages([
    ("system", HALLUCINATION_SYSTEM),
    ("human", """
<answer_to_verify>
{answer}
</answer_to_verify>

<retrieved_context>
{context_block}
</retrieved_context>

Instruction: Perform a claim-by-claim audit. Return JSON.
"""),
])

def _chunks_to_context(chunks: List[Document], max_len: int = 800) -> str:
    parts = []
    for d in chunks[:10]:
        meta = d.metadata
        parts.append(f'<excerpt doc_id="{meta.get("document_id", "")}" section="{meta.get("section_number", "")}">\n{d.page_content[:max_len]}\n</excerpt>')
    return "\n".join(parts)

def grade_hallucination(
    answer: str,
    chunks: List[Document],
    llm: Optional[ChatOllama] = None,
) -> Dict[str, Any]:
    """Hallucination Grader (CRAG): LCEL chain."""
    llm = llm or _get_llm()
    parser = JsonOutputParser()
    chain = hallucination_prompt | llm | parser
    context_block = _chunks_to_context(chunks, 800)
    try:
        out = chain.invoke({"answer": answer, "context_block": context_block})
    except Exception:
        return {"has_hallucination": False, "unsubstantiated_claims": [], "suggested_refined_query": ""}
    if not isinstance(out, dict) or "error" in out:
        return {"has_hallucination": False, "unsubstantiated_claims": [], "suggested_refined_query": ""}
    return {
        "has_hallucination": bool(out.get("has_hallucination", False)),
        "unsubstantiated_claims": out.get("unsubstantiated_claims", []),
        "suggested_refined_query": out.get("suggested_refined_query", "").strip(),
        "thought_process": out.get("thought_process", ""),
    }


# --- Risk Agent ---
RISK_SYSTEM = """
<role>
You are an Expert Legal Risk Auditor specializing in commercial contracts. Your goal is to identify specific legal and financial risks for Acme Corp based on the provided answer and contract context.
</role>

<task_instructions>
1. Analyze the <final_answer> provided to the user and the supporting <contract_context>.
2. Identify material risks, focusing on:
   - Liability: Capped vs. Unlimited liability (especially for data breaches).
   - Termination: Lack of convenience termination or long notice periods.
   - Compliance: 72-hour breach notification or data handling requirements.
   - Contradictions: Conflicting governing laws or obligations across documents.
3. For each risk, provide a concise label and the exact document/section reference.
</task_instructions>

<constraints>
- Only flag "material" risks that impact Acme Corp's legal or financial standing.
- If no risks are found, return an empty list: {"risks": []}.
- Output ONLY valid raw JSON.
</constraints>

<output_format>
{
  "risks": [
    {
      "label": "Short description of the risk",
      "reference": "DocumentID Section N"
    }
  ]
}
</output_format>

<risk_benchmarks>
Example: "Unlimited liability for data breach in NDA" -> "nda_acme_vendor Section 4"
Example: "Short notification window (72h)" -> "data_processing_agreement Section 3"
</risk_benchmarks>
"""

risk_prompt = ChatPromptTemplate.from_messages([
    ("system", RISK_SYSTEM),
    ("human", """
<final_answer>
{answer}
</final_answer>

<contract_context>
{context_block}
</contract_context>

Instruction: Audit the final answer against the contract context and identify all material legal risks as JSON.
"""),
])

def flag_risks(
    answer: str,
    chunks: List[Document],
    llm: Optional[ChatOllama] = None,
) -> List[Dict[str, str]]:
    """Risk Flagging Agent: LCEL chain."""
    llm = llm or _get_llm()
    chain = risk_prompt | llm | JsonOutputParser()
    context_block = _chunks_to_context(chunks, 600)
    try:
        out = chain.invoke({"answer": answer, "context_block": context_block})
    except Exception:
        return []
    if not isinstance(out, dict) or "error" in out:
        return []
    risks = out.get("risks", [])
    if not isinstance(risks, list):
        return []
    return [
        {"label": str(r["label"]), "reference": str(r["reference"])}
        for r in risks
        if isinstance(r, dict) and r.get("label") and r.get("reference")
    ]


# --- Contradiction Agent ---
CONTRADICTION_SYSTEM = """
<role>
    You are a highly precise Senior Legal Auditor. Your task is to identify specific, material PAIRWISE CONTRADICTIONS between clauses from different legal agreements.
</role>

<task_instructions>
1. Carefully cross-reference the legal excerpts provided within the <contract_context> tags.
2. A genuine contradiction exists ONLY if Document A and Document B contain clauses that are mutually exclusive (i.e., fulfilling one guarantees violating the other) or establish directly conflicting standards.
3. IMPORTANT: Silence, omission, or lack of specificity in one document while the other document addresses a topic is NOT a contradiction. One document supplementing another is not a contradiction.
4. Focus on these high-risk areas: 
   - Confidentiality survival vs. data deletion timelines.
   - Conflicting Governing Law and Jurisdictions.
   - Liability caps vs. explicit unlimited liability clauses.
   - Differing breach notification windows (e.g., 24h vs. 72h).
</task_instructions>

<constraints>
- ONLY report conflicts between DIFFERENT documents.
- If there are no genuine contradictions, you MUST return an empty list for the "contradictions" key. Do not invent or force conflicts.
- Provide short, direct quotes or precise paraphrases for each claim.
- Output ONLY valid raw JSON. No conversational text, no preamble, and no markdown formatting blocks (do not use ```json).
</constraints>

<output_format>
{
  "contradictions": [
    {
      "document_a": "ID of first document",
      "document_b": "ID of second document",
      "claim_a": "Exact clause text or precise summary from Doc A",
      "claim_b": "Exact clause text or precise summary from Doc B",
      "topic": "The specific area of conflict (e.g., Governing Law)"
    }
  ]
}
</output_format>

<examples>
    <example_1>
        Doc A: "Confidentiality survives for 5 years."
        Doc B: "Delete all personal data within 30 days of termination."
        Topic: "Confidentiality Duration vs Data Retention"
        Verdict: Valid contradiction. Include in JSON.
    </example_1>
    <example_2>
        Doc A: "Notice period is 30 days."
        Doc B: [Does not mention notice period]
        Verdict: NOT a contradiction (Silence is not a conflict). Do not include.
    </example_2>
</examples>
"""

contradiction_prompt = ChatPromptTemplate.from_messages([
    ("system", CONTRADICTION_SYSTEM),
    ("human", """
<contract_context>
{context_block}
</contract_context>

Instruction: Identify all material pairwise contradictions in the provided excerpts and return as JSON.
"""),
])

def detect_contradictions(
    chunks: List[Document],
    llm: Optional[ChatOllama] = None,
) -> List[Dict[str, str]]:
    """Contradiction Detection Agent: LCEL chain."""
    doc_ids = set(d.metadata.get("document_id", "") for d in chunks)
    if len(doc_ids) < 2:
        return []
    llm = llm or _get_llm()
    chain = contradiction_prompt | llm | JsonOutputParser()
    context_block = _chunks_to_context(chunks[:12], 800)
    try:
        out = chain.invoke({"context_block": context_block})
    except Exception:
        return []
    if not isinstance(out, dict) or "error" in out:
        return []
    contradictions = out.get("contradictions", [])
    if not isinstance(contradictions, list):
        return []
    return [
        {
            "document_a": str(c["document_a"]),
            "document_b": str(c["document_b"]),
            "claim_a": str(c["claim_a"]),
            "claim_b": str(c["claim_b"]),
            "topic": str(c.get("topic", "General Conflict")),
        }
        for c in contradictions
        if isinstance(c, dict) and all(k in c for k in ("document_a", "document_b", "claim_a", "claim_b"))
    ]
