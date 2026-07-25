"""Research state definition for the LangGraph agent workflow."""

from __future__ import annotations

import time
import uuid
from typing import Any, TypedDict


class ResearchState(TypedDict):
    """Shared state for the research agent workflow.

    Every agent node reads from and writes to this state.
    """

    topic: str
    depth: str
    max_papers: int
    include_pdf: bool

    search_queries: list[str]
    papers: list[dict[str, Any]]
    chunks: list[dict[str, Any]]
    evidence: list[dict[str, Any]]

    draft_report: str
    final_report: str
    citations: list[str]

    trace: list[dict[str, Any]]
    errors: list[str]
    metrics: dict[str, Any]


def make_initial_state(
    topic: str,
    depth: str = "standard",
    max_papers: int = 10,
    include_pdf: bool = False,
) -> ResearchState:
    """Create a fresh ResearchState with default values."""
    return {
        "topic": topic,
        "depth": depth,
        "max_papers": max_papers,
        "include_pdf": include_pdf,
        "search_queries": [],
        "papers": [],
        "chunks": [],
        "evidence": [],
        "draft_report": "",
        "final_report": "",
        "citations": [],
        "trace": [],
        "errors": [],
        "metrics": {
            "num_tool_calls": 0,
            "latency_seconds": 0.0,
        },
    }


def record_trace(
    state: ResearchState,
    agent_name: str,
    action: str,
    input_summary: str = "",
    output_summary: str = "",
    success: bool = True,
    error: str = "",
    latency_seconds: float = 0.0,
) -> ResearchState:
    """Append a trace step to the state."""
    step = {
        "step_id": str(uuid.uuid4())[:8],
        "agent_name": agent_name,
        "action": action,
        "input_summary": input_summary,
        "output_summary": output_summary,
        "success": success,
        "error": error,
        "latency_seconds": round(latency_seconds, 3),
    }
    state["trace"].append(step)
    state["metrics"]["num_tool_calls"] = len(state["trace"])
    return state
