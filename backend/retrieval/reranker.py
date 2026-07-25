"""Reranker interface and placeholder implementations.

For MVP, an identity reranker (no re-ranking) and a heuristic reranker
are provided. A model-based reranker (e.g. BGE-reranker) can be plugged in.
"""

from __future__ import annotations

import logging
from typing import Any, Callable

from backend.schemas import PaperChunk

logger = logging.getLogger(__name__)

RerankerFn = Callable[[list[tuple[PaperChunk, float]], str], list[tuple[PaperChunk, float]]]


def identity_reranker(
    results: list[tuple[PaperChunk, float]], query: str
) -> list[tuple[PaperChunk, float]]:
    """No-op reranker: returns results as-is."""
    return results


def heuristic_reranker(
    results: list[tuple[PaperChunk, float]], query: str
) -> list[tuple[PaperChunk, float]]:
    """Heuristic reranker that boosts chunks with title or section matching query tokens.

    Applies a small score bonus (+0.1) if any query token appears in the
    chunk's title or section name.

    Args:
        results: List of (chunk, score) from the retriever.
        query: The original query string.

    Returns:
        Re-ranked results.
    """
    if not results:
        return []

    query_tokens = set(query.lower().split())

    scored: list[tuple[PaperChunk, float]] = []
    for chunk, score in results:
        bonus = 0.0
        title_lower = chunk.title.lower()
        section_lower = chunk.section.lower()
        for token in query_tokens:
            if token in title_lower or token in section_lower:
                bonus = max(bonus, 0.1)
        scored.append((chunk, score + bonus))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored


def get_reranker(name: str = "identity") -> RerankerFn:
    """Get a reranker function by name.

    Args:
        name: One of "identity", "heuristic".

    Returns:
        A reranker function.
    """
    if name == "heuristic":
        return heuristic_reranker
    return identity_reranker
