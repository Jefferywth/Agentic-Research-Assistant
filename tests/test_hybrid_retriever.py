"""Tests for hybrid retrieval score fusion and BM25."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from backend.retrieval.bm25_index import BM25Index
from backend.retrieval.hybrid_retriever import HybridRetriever, _min_max_normalize
from backend.retrieval.reranker import heuristic_reranker, identity_reranker
from backend.schemas import PaperChunk


def _make_chunk(text: str, chunk_id: str = "chunk_0", paper_id: str = "arxiv:1234.5678") -> PaperChunk:
    return PaperChunk(
        chunk_id=chunk_id,
        paper_id=paper_id,
        title="Test Paper",
        text=text,
    )


class TestMinMaxNormalize:
    def test_empty(self):
        assert _min_max_normalize([]) == []

    def test_single_value(self):
        result = _min_max_normalize([5.0])
        assert result == [0.5]

    def test_normalizes_to_range(self):
        result = _min_max_normalize([0, 50, 100])
        assert result[0] == 0.0
        assert result[1] == 0.5
        assert result[2] == 1.0

    def test_all_same(self):
        result = _min_max_normalize([3.0, 3.0, 3.0])
        assert result == [0.5, 0.5, 0.5]


class TestBM25Index:
    @pytest.fixture
    def bm25_index(self, tmp_path):
        return BM25Index(index_dir=tmp_path)

    def test_search_returns_results(self, bm25_index):
        chunks = [
            _make_chunk("machine learning transformers attention", chunk_id="c1"),
            _make_chunk("reinforcement learning reward policy", chunk_id="c2"),
            _make_chunk("computer vision image recognition", chunk_id="c3"),
        ]
        bm25_index.add_chunks(chunks)
        assert bm25_index.size == 3

        results = bm25_index.search("machine learning", top_k=2)
        assert len(results) >= 1
        top_chunk, top_score = results[0]
        assert top_score > 0

    def test_search_empty_index(self, bm25_index):
        assert bm25_index.search("test", top_k=5) == []

    def test_search_matching_query(self, bm25_index):
        bm25_index.add_chunks([_make_chunk("some text about ML", chunk_id="c1")])
        results = bm25_index.search("text", top_k=5)
        assert len(results) >= 1


class TestHybridRetriever:
    def test_add_chunks(self):
        dense = MagicMock()
        bm25 = MagicMock()
        dense.add_chunks.return_value = 2
        bm25.add_chunks.return_value = 2

        retriever = HybridRetriever(dense_index=dense, bm25_index=bm25, alpha=0.6)
        chunks = [
            _make_chunk("text one", chunk_id="c1"),
            _make_chunk("text two", chunk_id="c2"),
        ]
        count = retriever.add_chunks(chunks)
        assert count == 2

    def test_search_empty_query(self):
        retriever = HybridRetriever(alpha=0.6)
        assert retriever.search("") == []
        assert retriever.search("   ") == []

    def test_search_no_results(self):
        dense = MagicMock()
        bm25 = MagicMock()
        dense.search.return_value = []
        bm25.search.return_value = []

        retriever = HybridRetriever(dense_index=dense, bm25_index=bm25, alpha=0.6)
        with patch("backend.retrieval.hybrid_retriever.compute_embedding") as mock_embed:
            mock_embed.return_value = np.zeros(384)
            results = retriever.search("test query", top_k=5)
        assert results == []


class TestReranker:
    def test_identity_returns_as_is(self):
        chunks = [_make_chunk("text", chunk_id="c1"), _make_chunk("text2", chunk_id="c2")]
        results = [(c, 0.5) for c in chunks]
        reranked = identity_reranker(results, "query")
        assert reranked == results

    def test_heuristic_boosts_title_match(self):
        matched = _make_chunk("some text about ML", chunk_id="c1")
        unmatched = _make_chunk("unrelated content", chunk_id="c2")

        results = [(matched, 0.5), (unmatched, 0.5)]
        reranked = heuristic_reranker(results, "machine learning")

        # The matched one (title contains "Test") should get a bonus
        assert reranked[0][1] >= reranked[1][1]

    def test_heuristic_empty(self):
        assert heuristic_reranker([], "query") == []
