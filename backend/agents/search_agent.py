"""Search agent: executes arXiv searches from planner queries."""

from __future__ import annotations

import logging
import time
from typing import Any

from backend.agents.state import ResearchState, record_trace
from backend.schemas import Paper
from backend.tools.arxiv_search import search_arxiv

logger = logging.getLogger(__name__)


def search_agent_node(state: ResearchState, **kwargs: Any) -> ResearchState:
    """Search arXiv using queries from the planner.

    Executes each search query and collects unique papers.
    """
    start = time.time()
    agent_name = "search_agent"
    queries = state.get("search_queries", [])
    max_papers = state.get("max_papers", 10)

    logger.info("SearchAgent: executing %d queries (max_papers=%d)", len(queries), max_papers)

    all_papers: dict[str, Paper] = {}
    papers_per_query = max(1, max_papers // max(len(queries), 1))

    for query in queries:
        try:
            papers = search_arxiv(query, max_results=papers_per_query)
            for p in papers:
                all_papers[p.paper_id] = p
            logger.debug("SearchAgent: '%s' → %d papers", query, len(papers))
        except Exception as e:
            logger.warning("SearchAgent: query '%s' failed: %s", query, e)
            state["errors"].append(f"search_agent: query '{query}' failed: {e}")

    # Sort by paper_id for deterministic ordering and limit
    sorted_papers = sorted(all_papers.values(), key=lambda p: p.paper_id)
    state["papers"] = [p.model_dump() for p in sorted_papers[:max_papers]]

    latency = time.time() - start
    record_trace(
        state,
        agent_name=agent_name,
        action="search_arxiv",
        input_summary=f"{len(queries)} queries",
        output_summary=f"{len(state['papers'])} papers found",
        latency_seconds=latency,
    )

    logger.info("SearchAgent: collected %d unique papers", len(state["papers"]))
    return state
