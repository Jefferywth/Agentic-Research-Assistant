"""Planner agent: generates search queries and a research plan."""

from __future__ import annotations

import logging
import time
from typing import Any

from backend.agents.state import ResearchState, record_trace
from backend.llm.prompts import PLANNER_HUMAN_TEMPLATE, PLANNER_SYSTEM_PROMPT

logger = logging.getLogger(__name__)


def planner_node(state: ResearchState, llm: Any) -> ResearchState:
    """Plan search queries and subquestions for the research topic."""
    start = time.time()
    agent_name = "planner"
    topic = state.get("topic", "")
    depth = state.get("depth", "standard")

    logger.info("Planner: planning for topic '%s' (depth=%s)", topic, depth)

    try:
        messages = [
            {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": PLANNER_HUMAN_TEMPLATE.format(topic=topic, depth=depth),
            },
        ]

        plan = llm.generate_json(messages, schema_hint="search_queries, subquestions, selection_criteria")

        queries = plan.get("search_queries", [])
        if not queries:
            queries = [topic]

        state["search_queries"] = queries
        subquestions = plan.get("subquestions", [])
        criteria = plan.get("selection_criteria", [])

        latency = time.time() - start
        record_trace(
            state,
            agent_name=agent_name,
            action="generate_plan",
            input_summary=f"topic={topic}",
            output_summary=f"{len(queries)} queries, {len(subquestions)} subquestions, {len(criteria)} criteria",
            latency_seconds=latency,
        )

        logger.info("Planner: generated %d queries, %d subquestions", len(queries), len(subquestions))

    except Exception as e:
        latency = time.time() - start
        logger.error("Planner failed: %s", e)
        state["errors"].append(f"planner: {e}")
        # Fallback: use topic as the search query
        state["search_queries"] = [topic]
        record_trace(
            state,
            agent_name=agent_name,
            action="generate_plan",
            input_summary=f"topic={topic}",
            output_summary=f"fallback: 1 query ('{topic}')",
            success=False,
            error=str(e),
            latency_seconds=latency,
        )

    return state
