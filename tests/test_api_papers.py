"""Tests for the paper search API endpoint."""

from __future__ import annotations

from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


class TestPostSearchPapers:
    @patch("backend.api.routes_papers.search_arxiv")
    def test_search_returns_papers(self, mock_search):
        mock_search.return_value = [
            {
                "paper_id": "arxiv:1234.5678",
                "title": "Test Paper",
                "authors": ["John Doe"],
                "abstract": "Test abstract",
                "published": "2024-01-01",
                "url": "http://arxiv.org/abs/1234.5678",
                "pdf_url": "http://arxiv.org/pdf/1234.5678",
                "source": "arxiv",
                "categories": ["cs.AI"],
                "metadata": {},
            }
        ]

        response = client.post("/papers/search", json={"query": "LLM agents", "max_results": 5})
        assert response.status_code == 200
        data = response.json()
        assert "papers" in data
        assert len(data["papers"]) == 1
        assert data["papers"][0]["paper_id"] == "arxiv:1234.5678"
        mock_search.assert_called_once_with(query="LLM agents", max_results=5)

    @patch("backend.api.routes_papers.search_arxiv")
    def test_search_empty_query(self, mock_search):
        response = client.post("/papers/search", json={"query": "", "max_results": 10})
        assert response.status_code == 400

    @patch("backend.api.routes_papers.search_arxiv")
    def test_search_handles_error(self, mock_search):
        mock_search.side_effect = Exception("arXiv unavailable")

        response = client.post("/papers/search", json={"query": "test", "max_results": 5})
        assert response.status_code == 502
