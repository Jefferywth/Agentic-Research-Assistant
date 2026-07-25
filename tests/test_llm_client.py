"""Tests for LLM client abstraction."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from backend.llm.base import BaseLLMClient
from backend.llm.openai_compatible import OpenAICompatibleClient
from backend.llm.prompts import (
    PLANNER_SYSTEM_PROMPT,
    QA_SYSTEM_PROMPT,
    VERIFIER_SYSTEM_PROMPT,
    WRITER_SYSTEM_PROMPT,
    format_evidence_for_prompt,
    format_papers_for_prompt,
)


class TestBaseClient:
    def test_base_class_cannot_be_instantiated(self):
        with pytest.raises(TypeError):
            BaseLLMClient()  # type: ignore


class TestOpenAICompatibleClient:
    def test_initialization(self):
        client = OpenAICompatibleClient(
            api_key="test-key",
            base_url="https://api.openai.com/v1",
            model="gpt-4o-mini",
        )
        assert client.model_name == "gpt-4o-mini"

    @patch("openai.OpenAI")
    def test_generate_returns_text(self, mock_openai_class):
        mock_client = MagicMock()
        mock_openai_class.return_value = mock_client

        mock_response = MagicMock()
        mock_response.choices[0].message.content = "Hello, world!"
        mock_client.chat.completions.create.return_value = mock_response

        client = OpenAICompatibleClient(api_key="test", base_url="https://test.com/v1", model="gpt-4o-mini")
        result = client.generate(
            messages=[{"role": "user", "content": "Say hello"}],
            temperature=0.5,
            max_tokens=100,
        )

        assert result == "Hello, world!"
        mock_client.chat.completions.create.assert_called_once()

    @patch("openai.OpenAI")
    def test_generate_handles_empty_response(self, mock_openai_class):
        mock_client = MagicMock()
        mock_openai_class.return_value = mock_client

        mock_response = MagicMock()
        mock_response.choices[0].message.content = None
        mock_client.chat.completions.create.return_value = mock_response

        client = OpenAICompatibleClient(api_key="test", base_url="https://test.com/v1", model="gpt-4o-mini")
        result = client.generate(messages=[{"role": "user", "content": "Hi"}])
        assert result == ""

    @patch("openai.OpenAI")
    def test_generate_json_extracts_from_text(self, mock_openai_class):
        mock_client = MagicMock()
        mock_openai_class.return_value = mock_client

        mock_response = MagicMock()
        mock_response.choices[0].message.content = '{"answer": 42}'
        mock_client.chat.completions.create.return_value = mock_response

        client = OpenAICompatibleClient(api_key="test", base_url="https://test.com/v1", model="gpt-4o-mini")
        result = client.generate_json(
            messages=[{"role": "user", "content": "Return JSON"}],
        )

        assert result == {"answer": 42}

    @patch("openai.OpenAI")
    def test_generate_json_extracts_from_markdown(self, mock_openai_class):
        mock_client = MagicMock()
        mock_openai_class.return_value = mock_client

        mock_response = MagicMock()
        mock_response.choices[0].message.content = 'Here is the JSON:\n```json\n{"key": "value"}\n```'
        mock_client.chat.completions.create.return_value = mock_response

        client = OpenAICompatibleClient(api_key="test", base_url="https://test.com/v1", model="gpt-4o-mini")
        result = client.generate_json(messages=[{"role": "user", "content": "Return JSON"}])

        assert result == {"key": "value"}

    @patch("openai.OpenAI")
    def test_generate_json_returns_error_on_failure(self, mock_openai_class):
        mock_client = MagicMock()
        mock_openai_class.return_value = mock_client

        mock_response = MagicMock()
        mock_response.choices[0].message.content = "I cannot return JSON today."
        mock_client.chat.completions.create.return_value = mock_response

        client = OpenAICompatibleClient(api_key="test", base_url="https://test.com/v1", model="gpt-4o-mini")
        result = client.generate_json(messages=[{"role": "user", "content": "Return JSON"}])

        assert "_error" in result
        assert result["_error"] == "json_parse_failed"

    @patch("openai.OpenAI")
    def test_generate_raises_on_api_error(self, mock_openai_class):
        mock_client = MagicMock()
        mock_openai_class.return_value = mock_client
        mock_client.chat.completions.create.side_effect = Exception("API Error")

        client = OpenAICompatibleClient(api_key="test", base_url="https://test.com/v1", model="gpt-4o-mini")
        with pytest.raises(Exception, match="API Error"):
            client.generate(messages=[{"role": "user", "content": "Hi"}])


class TestPrompts:
    def test_planner_system_prompt_contains_key_instructions(self):
        assert "search_queries" in PLANNER_SYSTEM_PROMPT
        assert "subquestions" in PLANNER_SYSTEM_PROMPT
        assert "selection_criteria" in PLANNER_SYSTEM_PROMPT

    def test_writer_system_prompt_contains_citation_format(self):
        assert "arxiv:" in WRITER_SYSTEM_PROMPT
        assert "citations" in WRITER_SYSTEM_PROMPT.lower()

    def test_verifier_system_prompt_contains_status_types(self):
        assert "supported" in VERIFIER_SYSTEM_PROMPT
        assert "partially_supported" in VERIFIER_SYSTEM_PROMPT
        assert "unsupported" in VERIFIER_SYSTEM_PROMPT

    def test_qa_system_prompt_contains_grounding_rules(self):
        assert "evidence" in QA_SYSTEM_PROMPT.lower()
        assert "confidence" in QA_SYSTEM_PROMPT

    def test_format_papers_for_prompt(self):
        papers = [
            {"paper_id": "arxiv:1234.5678", "title": "Test Paper", "authors": ["Alice"], "abstract": "This is a test."},
        ]
        formatted = format_papers_for_prompt(papers)
        assert "arxiv:1234.5678" in formatted
        assert "Test Paper" in formatted

    def test_format_papers_respects_max(self):
        papers = [
            {"paper_id": f"arxiv:{i}", "title": f"Paper {i}", "authors": [], "abstract": "x"}
            for i in range(20)
        ]
        formatted = format_papers_for_prompt(papers, max_papers=5)
        # Count paper ID occurrences
        count = formatted.count("arxiv:")
        assert count <= 5

    def test_format_evidence_for_prompt(self):
        chunk = {"paper_id": "arxiv:1234", "section": "Introduction", "text": "Some evidence text."}
        formatted = format_evidence_for_prompt([(chunk, 0.95)])
        assert "arxiv:1234" in formatted
        assert "0.95" in formatted
