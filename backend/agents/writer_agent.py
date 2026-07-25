"""Writer agent: generates the final structured literature review."""

from __future__ import annotations

import logging
import time
from typing import Any

from backend.agents.state import ResearchState, record_trace
from backend.llm.prompts import (
    WRITER_HUMAN_TEMPLATE,
    WRITER_SYSTEM_PROMPT,
    format_evidence_for_prompt,
    format_papers_for_prompt,
)

logger = logging.getLogger(__name__)


def writer_agent_node(state: ResearchState, llm: Any) -> ResearchState:
    """Generate a structured literature review from papers and evidence."""
    start = time.time()
    agent_name = "writer_agent"
    topic = state.get("topic", "")
    papers = state.get("papers", [])
    chunks = state.get("chunks", [])
    max_papers = state.get("max_papers", 10)

    logger.info("WriterAgent: writing report for '%s' (%d papers, %d chunks)", topic, len(papers), len(chunks))

    # Format inputs
    papers_text = format_papers_for_prompt(papers, max_papers=max_papers)

    # Prepare evidence from chunks (convert dicts to PaperChunk-like format)
    evidence_for_prompt = []
    for c in chunks[:30]:
        evidence_for_prompt.append((c, 0.5))

    evidence_text = format_evidence_for_prompt(evidence_for_prompt, max_chunks=30)

    # Collect citation IDs
    citation_ids = [p.get("paper_id", "") for p in papers if p.get("paper_id")]
    state["citations"] = citation_ids

    try:
        messages = [
            {"role": "system", "content": WRITER_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": WRITER_HUMAN_TEMPLATE.format(
                    topic=topic,
                    papers_text=papers_text,
                    evidence_text=evidence_text,
                ),
            },
        ]

        report = llm.generate(
            messages,
            temperature=0.3,
            max_tokens=4096,
        )

        state["draft_report"] = report
        state["final_report"] = report

        latency = time.time() - start
        record_trace(
            state,
            agent_name=agent_name,
            action="write_report",
            input_summary=f"topic={topic}, {len(papers)} papers",
            output_summary=f"report={len(report)} chars, {len(citation_ids)} citations",
            latency_seconds=latency,
        )

        logger.info("WriterAgent: report generated (%d chars, %d citations)", len(report), len(citation_ids))

    except Exception as e:
        latency = time.time() - start
        logger.error("WriterAgent failed: %s", e)
        state["errors"].append(f"writer_agent: {e}")
        state["draft_report"] = f"Error generating report: {e}"
        state["final_report"] = state["draft_report"]
        record_trace(
            state,
            agent_name=agent_name,
            action="write_report",
            input_summary=f"topic={topic}",
            output_summary="failed",
            success=False,
            error=str(e),
            latency_seconds=latency,
        )

    return state
