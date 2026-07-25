"""Tests for arXiv search functionality."""

from __future__ import annotations

from datetime import datetime
from unittest.mock import MagicMock, patch

import arxiv
import pytest

from backend.tools.arxiv_search import _normalize_arxiv_result, search_arxiv


def _make_mock_result(
    entry_id: str = "http://arxiv.org/abs/1234.5678",
    title: str = "A Test Paper on LLM Agents",
    authors: list[str] | None = None,
    summary: str = "This paper presents a novel approach to LLM agents.",
    published: datetime | None = None,
    categories: list[str] | None = None,
    pdf_url: str | None = "http://arxiv.org/pdf/1234.5678",
) -> arxiv.Result:
    if authors is None:
        authors = ["John Doe", "Jane Smith"]
    if published is None:
        published = datetime(2024, 6, 1)
    if categories is None:
        categories = ["cs.AI", "cs.CL"]

    result = MagicMock(spec=arxiv.Result)
    result.entry_id = entry_id
    result.title = title
    result.authors = [MagicMock(spec=arxiv.Result.Author) for _ in authors]
    for i, name in enumerate(authors):
        result.authors[i].name = name
    result.summary = summary
    result.published = published
    result.categories = categories
    result.pdf_url = pdf_url
    result.doi = ""
    result.comment = ""
    result.journal_ref = ""
    result.primary_category = "cs.AI"

    # Configure get_short_id based on entry_id
    short_id = entry_id.split("arxiv.org/abs/")[-1]
    result.get_short_id.return_value = short_id

    return result


class TestNormalizeArxivResult:
    def test_basic_normalization(self):
        result = _make_mock_result()
        paper = _normalize_arxiv_result(result)

        assert paper.paper_id == "arxiv:1234.5678"
        assert paper.title == "A Test Paper on LLM Agents"
        assert paper.authors == ["John Doe", "Jane Smith"]
        assert paper.abstract == "This paper presents a novel approach to LLM agents."
        assert paper.published == "2024-06-01"
        assert paper.source == "arxiv"
        assert paper.categories == ["cs.AI", "cs.CL"]

    def test_pdf_url_fallback(self):
        result = _make_mock_result(pdf_url=None)
        paper = _normalize_arxiv_result(result)
        assert paper.pdf_url == "https://arxiv.org/pdf/1234.5678"

    def test_old_arxiv_id_format(self):
        result = _make_mock_result(entry_id="http://arxiv.org/abs/quant-ph/0201082")
        paper = _normalize_arxiv_result(result)
        assert paper.paper_id == "arxiv:quant-ph/0201082"

    def test_title_stripped(self):
        result = _make_mock_result(title="  Spaced Title  ")
        paper = _normalize_arxiv_result(result)
        assert paper.title == "Spaced Title"


class TestSearchArxiv:
    @patch("backend.tools.arxiv_search.arxiv.Client")
    def test_search_returns_papers(self, mock_client_class):
        mock_client = MagicMock()
        mock_client_class.return_value = mock_client

        mock_result = _make_mock_result()
        mock_client.results.return_value = [mock_result]

        papers = search_arxiv("test query", max_results=5)

        assert len(papers) == 1
        assert papers[0].paper_id == "arxiv:1234.5678"
        mock_client_class.assert_called_once()

    @patch("backend.tools.arxiv_search.arxiv.Client")
    def test_search_empty_query(self, mock_client_class):
        papers = search_arxiv("")
        assert papers == []
        mock_client_class.assert_not_called()

        papers = search_arxiv("   ")
        assert papers == []
        mock_client_class.assert_not_called()

    @patch("backend.tools.arxiv_search.arxiv.Client")
    def test_search_handles_network_error(self, mock_client_class):
        mock_client = MagicMock()
        mock_client_class.return_value = mock_client
        mock_client.results.side_effect = Exception("Network error")

        with pytest.raises(Exception, match="Network error"):
            search_arxiv("failing query")

    @patch("backend.tools.arxiv_search.arxiv.Client")
    def test_search_skips_bad_results(self, mock_client_class):
        mock_client = MagicMock()
        mock_client_class.return_value = mock_client

        good = _make_mock_result()
        mock_client.results.return_value = [good, None]

        papers = search_arxiv("query")
        assert len(papers) == 1
