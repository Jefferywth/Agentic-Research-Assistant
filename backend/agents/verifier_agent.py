"""Verifier agent: checks whether claims are supported by evidence."""

from __future__ import annotations

import logging
import time
from typing import Any

from backend.agents.state import ResearchState, record_trace
from backend.llm.prompts import (
    VERIFIER_HUMAN_TEMPLATE,
    VERIFIER_SYSTEM_PROMPT,
    format_evidence_for_prompt,
)

logger = logging.getLogger(__name__)


def verifier_agent_node(state: ResearchState, llm: Any) -> ResearchState:
    """Verify claims in the draft report against available evidence.

    For MVP, this is a lightweight check:
    1. If LLM is available, use it to classify claims.
    2. Otherwise, skip verification with a note.
    """
    start = time.time()
    agent_name = "verifier_agent"
    report = state.get("draft_report", "")
    chunks = state.get("chunks", [])

    if not report:
        logger.warning("VerifierAgent: no draft report to verify")
        record_trace(state, agent_name=agent_name, action="verify", input_summary="empty report", output_summary="skipped")
        return state

    logger.info("VerifierAgent: verifying report (%d chars, %d evidence chunks)", len(report), len(chunks))

    # Convert chunks to evidence format
    evidence_for_prompt = [(c, 0.5) for c in chunks[:30]]
    evidence_text = format_evidence_for_prompt(evidence_for_prompt, max_chunks=30)

    if not evidence_text.strip() or not chunks:
        # No evidence to verify against — mark as unverifiable
        note = "Report generated but no evidence chunks available for verification."
        state["errors"].append(f"verifier: {note}")
        record_trace(
            state,
            agent_name=agent_name,
            action="verify",
            input_summary=f"report={len(report)} chars, 0 evidence chunks",
            output_summary="skipped: no evidence",
            success=False,
            error=note,
            latency_seconds=time.time() - start,
        )
        return state

    try:
        messages = [
            {"role": "system", "content": VERIFIER_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": VERIFIER_HUMAN_TEMPLATE.format(
                    report_text=report[:4000],  # Limit report length
                    evidence_text=evidence_text[:6000],  # Limit evidence length
                ),
            },
        ]

        result = llm.generate_json(messages, schema_hint="claims list with status")
        claims = result.get("claims", [])

        supported = sum(1 for c in claims if c.get("status") == "supported")
        partial = sum(1 for c in claims if c.get("status") == "partially_supported")
        unsupported = sum(1 for c in claims if c.get("status") == "unsupported")

        latency = time.time() - start
        record_trace(
            state,
            agent_name=agent_name,
            action="verify_claims",
            input_summary=f"report={len(report)} chars, {len(chunks)} chunks",
            output_summary=f"{len(claims)} claims: {supported} supported, {partial} partial, {unsupported} unsupported",
            latency_seconds=latency,
        )

        # Store verification result in evidence
        verification_result = {
            "total_claims": len(claims),
            "supported": supported,
            "partially_supported": partial,
            "unsupported": unsupported,
        }
        state["evidence"] = [verification_result]
        # If all claims are supported/partial, draft_report becomes final_report
        if unsupported == 0:
            logger.info("VerifierAgent: all claims verified successfully")
        else:
            logger.warning("VerifierAgent: %d/%d claims unsupported", unsupported, len(claims))

    except Exception as e:
        latency = time.time() - start
        logger.warning("VerifierAgent: verification failed (non-fatal): %s", e)
        state["errors"].append(f"verifier: {e}")
        # Non-fatal: report is still usable
        state["evidence"] = [{"note": "Verification skipped due to LLM error"}]
        record_trace(
            state,
            agent_name=agent_name,
            action="verify_claims",
            input_summary=f"report={len(report)} chars",
            output_summary="verification failed (non-fatal)",
            success=False,
            error=str(e),
            latency_seconds=time.time() - start,
        )

    return state
