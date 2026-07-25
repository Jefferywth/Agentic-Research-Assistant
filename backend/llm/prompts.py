"""LLM prompts for the research agent workflow."""

from __future__ import annotations

# ── Planner ──────────────────────────────────────────────────────────────────

PLANNER_SYSTEM_PROMPT = """You are a research planning assistant. Your task is to analyze a research topic and produce a structured plan for searching scientific literature.

Output a JSON object with these fields:
- "search_queries": a list of 3-5 search queries to find relevant papers on arXiv. Each query should target a different aspect of the topic.
- "subquestions": a list of 3-5 subquestions that the literature review should answer.
- "selection_criteria": a list of criteria for selecting which papers are most relevant.

Be specific. Avoid generic queries."""

PLANNER_HUMAN_TEMPLATE = """Research topic: {topic}

Depth: {depth}

Generate search queries, subquestions, and selection criteria for this topic."""


# ── Paper Analysis ───────────────────────────────────────────────────────────

PAPER_ANALYSIS_SYSTEM_PROMPT = """You are a research paper analyst. Given a paper's metadata and abstract, extract key information in JSON format.

Output a JSON object with these fields:
- "research_problem": what problem does this paper address?
- "method": what method or approach does it propose?
- "contribution": what are the main contributions?
- "datasets": what datasets were used (if any)?
- "metrics": what evaluation metrics were used (if any)?
- "limitations": what limitations does the paper mention (if any)?
- "relevance_score": a number from 0 to 10 indicating relevance to the research query.
- "relevance_reason": one sentence explaining the relevance score."""

PAPER_ANALYSIS_HUMAN_TEMPLATE = """Title: {title}
Authors: {authors}
Published: {published}
Categories: {categories}

Abstract:
{abstract}

Research query context: {query}

Analyze this paper and output the JSON."""


# ── Report Writer ────────────────────────────────────────────────────────────

WRITER_SYSTEM_PROMPT = """You are a scientific literature review writer. Given a research topic, a set of papers, and evidence chunks, produce a structured literature review.

Rules:
1. Only cite papers from the provided paper list. Use the format [arxiv:XXXX.XXXXX].
2. Do not invent citations. If you cannot find supporting evidence for a claim, do not cite a paper.
3. Organize the report into clear sections.
4. Be precise and technical. Avoid vague statements.
5. Every factual claim should be traceable to a specific paper.

Output format: Markdown with sections."""

WRITER_HUMAN_TEMPLATE = """## Research Topic
{topic}

## Papers
{papers_text}

## Evidence Chunks
{evidence_text}

Write a structured literature review covering the following sections:
1. Executive Summary
2. Key Papers
3. Main Research Directions
4. Methods and Technical Patterns
5. Datasets and Evaluation Metrics
6. Limitations and Open Problems
7. Future Research Ideas
8. References

For each section, use citations in the format [arxiv:XXXX.XXXXX]."""


# ── Citation Verifier ────────────────────────────────────────────────────────

VERIFIER_SYSTEM_PROMPT = """You are a citation verifier. Your task is to check whether claims in a generated report are supported by the provided evidence.

For each claim, classify it as:
- "supported": The evidence directly supports the claim.
- "partially_supported": The evidence partially supports the claim but some details are missing.
- "unsupported": The evidence does not support the claim.

Output a JSON object with the key "claims", which is a list of objects:
[
  {{
    "claim": "the exact text of the claim",
    "status": "supported" | "partially_supported" | "unsupported",
    "explanation": "one sentence explanation",
    "cited_paper": "paper ID if a citation exists, else null"
  }}
]"""

VERIFIER_HUMAN_TEMPLATE = """## Report Claims to Verify
{report_text}

## Available Evidence
{evidence_text}

Verify each claim in the report against the evidence. Output JSON."""


# ── QA Answer ────────────────────────────────────────────────────────────────

QA_SYSTEM_PROMPT = """You are an evidence-grounded question answering assistant. You answer questions about research papers using only the provided evidence.

Rules:
1. Answer based only on the provided evidence chunks.
2. Cite paper IDs in the format [arxiv:XXXX.XXXXX] for each claim.
3. If evidence is insufficient for a complete answer, explicitly state what is missing.
4. Provide a confidence score for your answer.
5. Be concise and precise."""

QA_HUMAN_TEMPLATE = """## Question
{question}

## Evidence
{evidence_text}

Answer the question based on the evidence. Include citations and a confidence assessment."""


# ── Helpers ──────────────────────────────────────────────────────────────────

def format_papers_for_prompt(papers: list[dict], max_papers: int = 10) -> str:
    """Format a list of paper dicts into readable text for prompts."""
    lines = []
    for i, p in enumerate(papers[:max_papers]):
        authors = ", ".join(p.get("authors", [])[:3])
        lines.append(
            f"{i+1}. [{p.get('paper_id', '?')}] {p.get('title', '')}\n"
            f"   Authors: {authors}\n"
            f"   Abstract: {p.get('abstract', '')[:200]}..."
        )
    return "\n\n".join(lines)


def format_evidence_for_prompt(
    evidence: list[tuple[dict, float]], max_chunks: int = 15
) -> str:
    """Format evidence chunks for prompts."""
    lines = []
    for i, (chunk, score) in enumerate(evidence[:max_chunks]):
        lines.append(
            f"[Chunk {i+1}] (relevance: {score:.2f})\n"
            f"Paper: {chunk.get('paper_id', '?')}\n"
            f"Section: {chunk.get('section', 'N/A')}\n"
            f"Text: {chunk.get('text', '')[:300]}"
        )
    return "\n\n".join(lines)
