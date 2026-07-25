"""Research agent and QA endpoints."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException

from backend.agents.graph import ResearchWorkflow
from backend.config import provider_key_env, settings
from backend.llm import get_llm_client
from backend.schemas import (
    AgentTraceStep,
    AskRequest,
    AskResponse,
    EvidenceChunk,
    ResearchRunRequest,
    ResearchRunResponse,
    Paper,
)
from backend.tools.paper_store import PaperStore

logger = logging.getLogger(__name__)

router = APIRouter()


def _state_to_response(state: dict[str, Any]) -> ResearchRunResponse:
    """Convert a ResearchState dict to a ResearchRunResponse."""
    # Convert paper dicts to Paper objects
    papers = []
    for p in state.get("papers", []):
        if isinstance(p, dict):
            try:
                papers.append(Paper(**p))
            except Exception as e:
                logger.warning("Failed to convert paper dict: %s", e)

    # Convert trace steps
    trace = []
    for t in state.get("trace", []):
        if isinstance(t, dict):
            try:
                trace.append(AgentTraceStep(**t))
            except Exception as e:
                logger.warning("Failed to convert trace step: %s", e)

    return ResearchRunResponse(
        topic=state.get("topic", ""),
        report=state.get("final_report", state.get("draft_report", "")),
        papers=papers,
        citations=state.get("citations", []),
        trace=trace,
        metrics=state.get("metrics", {}),
    )


@router.post("/research/run", response_model=ResearchRunResponse)
def run_research(request: ResearchRunRequest):
    """Run the full research agent workflow for a given topic."""
    logger.info("POST /research/run: topic='%s'", request.topic)

    # Validate config
    if not settings.llm_api_key:
        raise HTTPException(
            status_code=500,
            detail=f"LLM API key not configured. Set {provider_key_env(settings.llm_provider)} in .env",
        )

    try:
        llm = get_llm_client()
    except ValueError as e:
        raise HTTPException(status_code=500, detail=str(e))

    workflow = ResearchWorkflow(llm)

    try:
        result = workflow.run(
            topic=request.topic,
            depth=request.depth,
            max_papers=request.max_papers,
            include_pdf=request.include_pdf,
        )
    except Exception as e:
        logger.error("Research workflow failed: %s", e)
        raise HTTPException(status_code=500, detail=f"Research workflow failed: {e}")

    has_errors = result.get("errors", [])
    response = _state_to_response(result)

    if has_errors:
        logger.warning("Research completed with %d errors: %s", len(has_errors), has_errors[:3])

    return response


@router.post("/research/ask", response_model=AskResponse)
def ask_question(request: AskRequest):
    """Answer a question using evidence from indexed papers.

    For MVP, this uses a basic retrieval + LLM approach.
    A full implementation will be in Phase 6.
    """
    logger.info("POST /research/ask: question='%s'", request.question)

    # Validate config
    if not settings.llm_api_key:
        raise HTTPException(
            status_code=500,
            detail=f"LLM API key not configured. Set {provider_key_env(settings.llm_provider)} in .env",
        )

    # Load indexed chunks
    store = PaperStore()
    all_chunks = store.get_all_chunks()

    if not all_chunks:
        raise HTTPException(status_code=404, detail="No indexed papers found. Run a research task first.")

    try:
        llm = get_llm_client()
    except ValueError as e:
        raise HTTPException(status_code=500, detail=str(e))

    # Simple retrieval-based QA
    from backend.retrieval.hybrid_retriever import HybridRetriever

    retriever = HybridRetriever()
    retriever.add_chunks(all_chunks)
    results = retriever.search(request.question, top_k=request.top_k)

    if not results:
        return AskResponse(
            answer="No relevant evidence found for this question.",
            evidence=[],
            citations=[],
            confidence=0.0,
            warnings=["No evidence found"],
        )

    # Format evidence for LLM
    from backend.llm.prompts import QA_HUMAN_TEMPLATE, QA_SYSTEM_PROMPT

    evidence_lines = []
    for chunk, score in results:
        evidence_lines.append(
            f"Paper: {chunk.paper_id}\nRelevance: {score:.2f}\nText: {chunk.text[:300]}"
        )

    evidence_text = "\n\n".join(evidence_lines)

    messages = [
        {"role": "system", "content": QA_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": QA_HUMAN_TEMPLATE.format(
                question=request.question,
                evidence_text=evidence_text,
            ),
        },
    ]

    try:
        answer = llm.generate(messages, temperature=0.2, max_tokens=1024)
    except Exception as e:
        logger.error("QA generation failed: %s", e)
        answer = f"Answer generation failed: {e}"

    # Build citations from evidence
    seen_ids = set()
    citations = []
    evidence_chunks = []
    for chunk, score in results:
        if chunk.paper_id not in seen_ids:
            seen_ids.add(chunk.paper_id)
            citations.append(chunk.paper_id)
        evidence_chunks.append(
            EvidenceChunk(
                paper_id=chunk.paper_id,
                chunk_id=chunk.chunk_id,
                text=chunk.text[:200],
                score=round(score, 4),
            )
        )

    confidence = round(min(results[0][1] if results else 0.0, 1.0), 3)
    warnings = []
    if confidence < 0.3:
        warnings.append("Low confidence: retrieved evidence has weak relevance.")

    return AskResponse(
        answer=answer,
        evidence=evidence_chunks,
        citations=citations[:10],
        confidence=confidence,
        warnings=warnings,
    )
