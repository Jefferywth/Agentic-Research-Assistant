"""LangGraph workflow for the research agent.

Workflow:
    planner → search → reader → writer → verifier → end
"""

from __future__ import annotations

import logging
import time
from functools import partial
from typing import Any

from backend.agents.planner import planner_node
from backend.agents.reader_agent import reader_agent_node
from backend.agents.search_agent import search_agent_node
from backend.agents.state import ResearchState, make_initial_state
from backend.agents.verifier_agent import verifier_agent_node
from backend.agents.writer_agent import writer_agent_node

logger = logging.getLogger(__name__)


class ResearchWorkflow:
    """Orchestrates the research agent workflow using LangGraph.

    Usage:
        workflow = ResearchWorkflow(llm_client)
        result = workflow.run(topic="LLM agents")
    """

    def __init__(self, llm_client: Any):
        self.llm = llm_client
        self._graph = self._build_graph()

    def _build_graph(self):
        """Build the LangGraph StateGraph."""
        from langgraph.graph import END, StateGraph

        # Create node wrappers that pass the LLM client
        def planner_wrapper(state: ResearchState) -> ResearchState:
            return planner_node(state, self.llm)

        def writer_wrapper(state: ResearchState) -> ResearchState:
            return writer_agent_node(state, self.llm)

        def verifier_wrapper(state: ResearchState) -> ResearchState:
            return verifier_agent_node(state, self.llm)

        graph = StateGraph(ResearchState)

        # Add nodes
        graph.add_node("planner", planner_wrapper)
        graph.add_node("search", search_agent_node)
        graph.add_node("reader", reader_agent_node)
        graph.add_node("writer", writer_wrapper)
        graph.add_node("verifier", verifier_wrapper)

        # Add edges
        graph.set_entry_point("planner")
        graph.add_edge("planner", "search")
        graph.add_edge("search", "reader")
        graph.add_edge("reader", "writer")
        graph.add_edge("writer", "verifier")
        graph.add_edge("verifier", END)

        return graph.compile()

    def run(
        self,
        topic: str,
        depth: str = "standard",
        max_papers: int = 10,
        include_pdf: bool = False,
    ) -> ResearchState:
        """Execute the full research workflow.

        Args:
            topic: Research topic or question.
            depth: 'quick', 'standard', or 'deep'.
            max_papers: Maximum papers to retrieve.
            include_pdf: Whether to download and parse PDFs.

        Returns:
            Final ResearchState with report, citations, trace, and metrics.
        """
        overall_start = time.time()
        logger.info("ResearchWorkflow: starting topic='%s' depth=%s max_papers=%d", topic, depth, max_papers)

        initial_state = make_initial_state(
            topic=topic,
            depth=depth,
            max_papers=max_papers,
            include_pdf=include_pdf,
        )

        try:
            final_state = self._graph.invoke(initial_state)
        except Exception as e:
            logger.error("ResearchWorkflow: graph execution failed: %s", e)
            final_state = initial_state
            final_state["errors"].append(f"workflow: {e}")
            final_state["final_report"] = f"Research workflow failed: {e}"

        total_time = time.time() - overall_start
        final_state["metrics"]["latency_seconds"] = round(total_time, 3)
        logger.info(
            "ResearchWorkflow: completed in %.1fs, %d errors",
            total_time,
            len(final_state.get("errors", [])),
        )

        return final_state
