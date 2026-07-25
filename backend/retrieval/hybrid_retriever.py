"""Hybrid retriever combining dense (FAISS) and sparse (BM25) scores."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from numpy.typing import NDArray

from backend.config import settings
from backend.retrieval.bm25_index import BM25Index
from backend.retrieval.dense_index import DenseIndex
from backend.retrieval.embeddings import compute_embedding
from backend.schemas import PaperChunk

logger = logging.getLogger(__name__)


def _min_max_normalize(scores: list[float]) -> list[float]:
    """Min-max normalize scores to [0, 1]."""
    if not scores:
        return []
    min_s = min(scores)
    max_s = max(scores)
    if max_s - min_s < 1e-9:
        return [0.5] * len(scores)
    return [(s - min_s) / (max_s - min_s) for s in scores]


class HybridRetriever:
    """Retriever that fuses dense and sparse retrieval scores."""

    def __init__(
        self,
        dense_index: DenseIndex | None = None,
        bm25_index: BM25Index | None = None,
        alpha: float | None = None,
    ):
        self.dense = dense_index or DenseIndex()
        self.bm25 = bm25_index or BM25Index()
        self.alpha = alpha if alpha is not None else settings.retrieval_alpha

    def add_chunks(self, chunks: list[PaperChunk]) -> int:
        """Add chunks to both indexes.

        Args:
            chunks: List of PaperChunk objects.

        Returns:
            Total chunks added.
        """
        dense_count = self.dense.add_chunks(chunks)
        bm25_count = self.bm25.add_chunks(chunks)
        return max(dense_count, bm25_count)

    def search(self, query: str, top_k: int = 10) -> list[tuple[PaperChunk, float]]:
        """Hybrid search: fuse dense and BM25 results.

        Retrieves top_k * 2 candidates from each sub-retriever,
        normalizes scores via min-max, then fuses:

            hybrid_score = alpha * dense_score + (1 - alpha) * bm25_score

        Args:
            query: Natural language query.
            top_k: Number of final results.

        Returns:
            List of (PaperChunk, hybrid_score) tuples.
        """
        if not query or not query.strip():
            return []

        # Dense: embed query then search
        try:
            query_embedding = compute_embedding(query)
        except Exception as e:
            logger.warning("Failed to compute query embedding: %s", e)
            query_embedding = np.zeros(getattr(self.dense, "_index", None) is not None or 384)

        dense_results = self.dense.search(query_embedding, top_k=top_k * 2)

        # BM25
        bm25_results = self.bm25.search(query, top_k=top_k * 2)

        # Build chunk_id -> (dense_score, bm25_score) mapping
        chunk_scores: dict[str, dict[str, float]] = {}
        all_chunks: dict[str, PaperChunk] = {}

        for chunk, score in dense_results:
            chunk_scores.setdefault(chunk.chunk_id, {})["dense"] = score
            all_chunks[chunk.chunk_id] = chunk

        for chunk, score in bm25_results:
            entry = chunk_scores.setdefault(chunk.chunk_id, {})
            if "dense" not in entry:
                entry["dense"] = 0.0
            entry["bm25"] = score
            if chunk.chunk_id not in all_chunks:
                all_chunks[chunk.chunk_id] = chunk

        if not chunk_scores:
            return []

        # Normalize scores independently
        dense_scores_list = [v.get("dense", 0.0) for v in chunk_scores.values()]
        bm25_scores_list = [v.get("bm25", 0.0) for v in chunk_scores.values()]

        norm_dense = _min_max_normalize(dense_scores_list)
        norm_bm25 = _min_max_normalize(bm25_scores_list)

        # Fuse
        fused: list[tuple[str, float]] = []
        chunk_ids = list(chunk_scores.keys())
        for i, cid in enumerate(chunk_ids):
            hybrid = self.alpha * norm_dense[i] + (1 - self.alpha) * norm_bm25[i]
            fused.append((cid, hybrid))

        fused.sort(key=lambda x: x[1], reverse=True)

        results = [
            (all_chunks[cid], score) for cid, score in fused[:top_k] if score > 0
        ]
        return results

    @property
    def size(self) -> int:
        return max(self.dense.size, self.bm25.size)

    def clear(self) -> None:
        self.dense.clear()
        self.bm25.clear()
