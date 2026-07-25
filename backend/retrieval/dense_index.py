"""FAISS-based dense vector index for paper chunks."""

from __future__ import annotations

import logging
import os
import pickle
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from backend.config import settings
from backend.retrieval.embeddings import compute_embeddings, get_embedding_dim
from backend.schemas import PaperChunk

logger = logging.getLogger(__name__)


class DenseIndex:
    """FAISS index for dense retrieval over paper chunks."""

    def __init__(self, index_dir: Path | None = None):
        self.index_dir = index_dir or settings.index_dir
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self._index_path = self.index_dir / "faiss_index.bin"
        self._mapping_path = self.index_dir / "faiss_mapping.pkl"
        self._index = None
        self._chunks: list[PaperChunk] = []
        self._loaded = False

    def _lazy_init(self) -> None:
        """Ensure FAISS index is loaded/initialized."""
        if self._loaded:
            return
        self._loaded = True

        if self._index_path.exists() and self._mapping_path.exists():
            self._load()
        else:
            self._create_empty()

    def _create_empty(self) -> None:
        """Create an empty FAISS index."""
        import faiss

        dim = get_embedding_dim()
        self._index = faiss.IndexFlatIP(dim)
        self._chunks = []
        logger.info("Created empty FAISS index (dim=%d)", dim)

    def _load(self) -> None:
        """Load index and mapping from disk."""
        import faiss

        self._index = faiss.read_index(str(self._index_path))
        with open(self._mapping_path, "rb") as f:
            self._chunks = pickle.load(f)
        logger.info("Loaded FAISS index: %d vectors, %d chunks", self._index.ntotal, len(self._chunks))

    def _save(self) -> None:
        """Save index and mapping to disk."""
        import faiss

        faiss.write_index(self._index, str(self._index_path))
        with open(self._mapping_path, "wb") as f:
            pickle.dump(self._chunks, f)
        logger.debug("Saved FAISS index (%d vectors)", self._index.ntotal)

    def add_chunks(self, chunks: list[PaperChunk]) -> int:
        """Embed chunks and add to the index.

        Args:
            chunks: List of PaperChunk objects.

        Returns:
            Number of chunks added.
        """
        if not chunks:
            return 0

        self._lazy_init()

        texts = [c.text for c in chunks]
        embeddings = compute_embeddings(texts)

        vectors = np.array(embeddings, dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)

        import faiss

        faiss.normalize_L2(vectors)
        self._index.add(vectors)
        self._chunks.extend(chunks)
        self._save()

        logger.info("Added %d chunks to FAISS index (total: %d)", len(chunks), self._index.ntotal)
        return len(chunks)

    def search(self, query_embedding: NDArray[Any], top_k: int = 10) -> list[tuple[PaperChunk, float]]:
        """Search the index with a query embedding.

        Args:
            query_embedding: 1D numpy array.
            top_k: Number of results.

        Returns:
            List of (PaperChunk, score) tuples sorted by relevance.
        """
        self._lazy_init()

        if self._index.ntotal == 0:
            return []

        query_vec = np.array([query_embedding], dtype=np.float32)

        import faiss

        faiss.normalize_L2(query_vec)
        scores, indices = self._index.search(query_vec, min(top_k, self._index.ntotal))

        results: list[tuple[PaperChunk, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0 and idx < len(self._chunks):
                results.append((self._chunks[idx], float(score)))

        return results

    @property
    def size(self) -> int:
        self._lazy_init()
        return self._index.ntotal if self._index else 0

    def clear(self) -> None:
        self._loaded = True
        self._create_empty()
        self._save()
        logger.info("Cleared FAISS index")
