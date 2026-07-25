"""Tests for agent workflow nodes."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from backend.agents.planner import planner_node
from backend.agents.search_agent import search_agent_node
from backend.agents.state import make_initial_state
from backend.agents.verifier_agent import verifier_agent_node
from backend.agents.writer_agent import writer_agent_node


@pytest.fixture
def mock_llm():
    llm = MagicMock()
    llm.model_name = "gpt-4o-mini"
    return llm


@pytest.fixture
def basic_state():
    return make_initial_state(topic="Test research topic", depth="standard", max_papers=5)


class TestPlannerNode:
    def test_planner_generates_queries(self, basic_state, mock_llm):
        mock_llm.generate_json.return_value = {
            "search_queries": ["query1", "query2", "query3"],
            "subquestions": ["q1?", "q2?"],
            "selection_criteria": ["recent", "relevant"],
        }

        result = planner_node(basic_state, mock_llm)

        assert len(result["search_queries"]) == 3
        assert "query1" in result["search_queries"]
        assert len(result["errors"]) == 0

    def test_planner_fallback_on_failure(self, basic_state, mock_llm):
        mock_llm.generate_json.side_effect = Exception("LLM unavailable")

        result = planner_node(basic_state, mock_llm)

        # Should fall back to topic as the query
        assert len(result["search_queries"]) == 1
        assert result["search_queries"][0] == "Test research topic"
        assert len(result["errors"]) == 1

    def test_planner_empty_queries_fallback(self, basic_state, mock_llm):
        mock_llm.generate_json.return_value = {
            "search_queries": [],
            "subquestions": [],
            "selection_criteria": [],
        }

        result = planner_node(basic_state, mock_llm)
        assert len(result["search_queries"]) >= 1


class TestSearchAgentNode:
    @patch("backend.agents.search_agent.search_arxiv")
    def test_search_returns_papers(self, mock_search, basic_state):
        basic_state["search_queries"] = ["test query"]

        from backend.schemas import Paper

        mock_paper = Paper(
            paper_id="arxiv:test.1234",
            title="Test Paper",
            authors=["Author"],
            abstract="Abstract text.",
            published="2024-01-01",
            url="http://arxiv.org/abs/test.1234",
            pdf_url="http://arxiv.org/pdf/test.1234",
        )
        mock_search.return_value = [mock_paper]

        result = search_agent_node(basic_state)

        assert len(result["papers"]) == 1
        assert result["papers"][0]["paper_id"] == "arxiv:test.1234"
        mock_search.assert_called_once()

    @patch("backend.agents.search_agent.search_arxiv")
    def test_search_handles_failure(self, mock_search, basic_state):
        basic_state["search_queries"] = ["test query"]
        mock_search.side_effect = Exception("arXiv error")

        result = search_agent_node(basic_state)
        assert len(result["papers"]) == 0
        assert len(result["errors"]) >= 1

    def test_search_no_queries(self, basic_state):
        basic_state["search_queries"] = []
        result = search_agent_node(basic_state)
        assert len(result["papers"]) == 0


class TestWriterNode:
    def test_writer_generates_report(self, basic_state, mock_llm):
        basic_state["papers"] = [
            {
                "paper_id": "arxiv:test.1234",
                "title": "Test Paper",
                "authors": ["Author"],
                "abstract": "Abstract about testing.",
            }
        ]
        basic_state["chunks"] = [
            {"chunk_id": "c1", "paper_id": "arxiv:test.1234", "title": "Test", "text": "Evidence text."}
        ]

        mock_llm.generate.return_value = "# Literature Review\n\nThis is a test report."

        result = writer_agent_node(basic_state, mock_llm)

        assert "final_report" in result
        assert "Literature Review" in result["final_report"]
        assert len(result["citations"]) > 0

    def test_writer_fallback_on_error(self, basic_state, mock_llm):
        mock_llm.generate.side_effect = Exception("LLM error")
        result = writer_agent_node(basic_state, mock_llm)
        assert "Error" in result["final_report"]
        assert len(result["errors"]) >= 1


class TestVerifierNode:
    def test_verifier_skips_empty_report(self, basic_state, mock_llm):
        result = verifier_agent_node(basic_state, mock_llm)
        # Should skip verification without error
        assert "trace" in result

    def test_verifier_marks_no_evidence(self, basic_state, mock_llm):
        basic_state["draft_report"] = "Some report content."
        basic_state["chunks"] = []

        result = verifier_agent_node(basic_state, mock_llm)
        assert len(result["errors"]) >= 1

    def test_verifier_classifies_claims(self, basic_state, mock_llm):
        basic_state["draft_report"] = "Recent advances in LLM agents include tool use."
        basic_state["chunks"] = [
            {"chunk_id": "c1", "paper_id": "arxiv:test.1", "title": "Test", "text": "LLM agents can use tools."}
        ]

        mock_llm.generate_json.return_value = {
            "claims": [
                {"claim": "LLM agents use tools", "status": "supported", "explanation": "Found in evidence."}
            ]
        }

        result = verifier_agent_node(basic_state, mock_llm)
        assert len(result["evidence"]) > 0
        verification = result["evidence"][0]
        assert verification["total_claims"] == 1
        assert verification["supported"] == 1

    def test_verifier_tolerates_llm_failure(self, basic_state, mock_llm):
        basic_state["draft_report"] = "Some report."
        basic_state["chunks"] = [
            {"chunk_id": "c1", "paper_id": "arxiv:test.1", "title": "Test", "text": "Some evidence."}
        ]

        mock_llm.generate_json.side_effect = Exception("LLM error")

        # Should not raise
        result = verifier_agent_node(basic_state, mock_llm)
        assert len(result["errors"]) >= 1


class TestStateHelpers:
    def test_initial_state_defaults(self):
        state = make_initial_state(topic="Test")
        assert state["topic"] == "Test"
        assert state["depth"] == "standard"
        assert state["max_papers"] == 10
        assert state["include_pdf"] is False
        assert state["papers"] == []
        assert state["errors"] == []
        assert state["metrics"]["num_tool_calls"] == 0

    def test_initial_state_preserves_depth(self):
        state = make_initial_state(topic="Test", depth="deep")
        assert state["depth"] == "deep"

    def test_trace_recording(self):
        from backend.agents.state import record_trace

        state = make_initial_state(topic="T")
        state = record_trace(state, agent_name="test", action="test_action", input_summary="in", output_summary="out")
        assert len(state["trace"]) == 1
        assert state["trace"][0]["agent_name"] == "test"
        assert state["trace"][0]["action"] == "test_action"
        assert state["metrics"]["num_tool_calls"] == 1
