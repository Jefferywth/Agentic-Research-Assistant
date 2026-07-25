"""BM25 sparse retrieval index using rank-bm25."""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Any

import numpy as np

from backend.config import settings
from backend.schemas import PaperChunk

logger = logging.getLogger(__name__)


class BM25Index:
    """BM25 index for sparse retrieval over paper chunks."""

    def __init__(self, index_dir: Path | None = None, b: float = 0.75, k1: float = 1.5):
        self.index_dir = index_dir or settings.index_dir
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self.index_dir / "bm25_index.pkl"
        self._chunks_path = self.index_dir / "bm25_chunks.pkl"
        self._b = b
        self._k1 = k1
        self._index = None
        self._chunks: list[PaperChunk] = []
        self._loaded = False

    def _lazy_init(self) -> None:
        if self._loaded:
            return
        self._loaded = True

        if self._index_path.exists() and self._chunks_path.exists():
            self._load()

    def _tokenize(self, text: str) -> list[str]:
        """Simple whitespace + lowercase tokenizer."""
        return text.lower().split()

    def _build(self, chunks: list[PaperChunk]) -> None:
        """Build BM25 index from chunks."""
        from rank_bm25 import BM25Okapi

        tokenized = [self._tokenize(c.text) for c in chunks]
        self._index = BM25Okapi(tokenized, b=self._b, k1=self._k1)
        self._chunks = chunks

    def _save(self) -> None:
        if self._index is None:
            return
        with open(self._chunks_path, "wb") as f:
            pickle.dump(self._chunks, f)
        # BM25Okapi can be pickled via its corpus
        with open(self._index_path, "wb") as f:
            pickle.dump(self._index, f)
        logger.debug("Saved BM25 index (%d docs)", len(self._chunks))

    def _load(self) -> None:
        try:
            with open(self._chunks_path, "rb") as f:
                self._chunks = pickle.load(f)
            with open(self._index_path, "rb") as f:
                self._index = pickle.load(f)
            logger.info("Loaded BM25 index: %d docs", len(self._chunks))
        except Exception as e:
            logger.warning("Failed to load BM25 index: %s", e)
            self._chunks = []
            self._index = None

    def add_chunks(self, chunks: list[PaperChunk]) -> int:
        """Add chunks and rebuild the BM25 index.

        Note: BM25 requires a full rebuild on every addition.
        For small-scale usage this is acceptable.
        """
        if not chunks:
            return 0

        self._lazy_init()

        existing = self._chunks.copy() if self._chunks else []
        existing.extend(chunks)
        self._build(existing)
        self._save()

        logger.info("Added %d chunks to BM25 index (total: %d)", len(chunks), len(self._chunks))
        return len(chunks)

    def search(self, query: str, top_k: int = 10) -> list[tuple[PaperChunk, float]]:
        """Search the BM25 index.

        Args:
            query: Raw query string.
            top_k: Number of results.

        Returns:
            List of (PaperChunk, score) tuples.
        """
        self._lazy_init()

        if self._index is None or not self._chunks:
            return []

        tokenized_query = self._tokenize(query)
        scores = self._index.get_scores(tokenized_query)

        top_indices = np.argsort(scores)[::-1][:top_k]

        results: list[tuple[PaperChunk, float]] = []
        for idx in top_indices:
            score = float(scores[idx])
            results.append((self._chunks[idx], score))

        return results

    @property
    def size(self) -> int:
        self._lazy_init()
        return len(self._chunks) if self._chunks else 0

    def clear(self) -> None:
        self._index = None
        self._chunks = []
        self._loaded = True
        self._save()
        logger.info("Cleared BM25 index")
