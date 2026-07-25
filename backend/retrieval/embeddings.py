"""Embedding generation using sentence-transformers."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
from numpy.typing import NDArray

from backend.config import settings

logger = logging.getLogger(__name__)

# Lazy-loaded model
_model = None


def _get_model(model_name: str | None = None):
    """Lazily load the sentence-transformers model."""
    global _model
    if _model is None:
        import sentence_transformers

        name = model_name or settings.embedding_model
        logger.info("Loading embedding model: %s", name)
        _model = sentence_transformers.SentenceTransformer(name)
        logger.info("Embedding model loaded: %s", name)
    return _model


def compute_embeddings(
    texts: list[str],
    model_name: str | None = None,
    show_progress: bool = False,
) -> list[NDArray[Any]]:
    """Compute embeddings for a list of texts.

    Args:
        texts: List of text strings to embed.
        model_name: Override the default embedding model.
        show_progress: Show a progress bar.

    Returns:
        List of numpy arrays, each of shape (embedding_dim,).
    """
    if not texts:
        return []

    model = _get_model(model_name)
    embeddings = model.encode(texts, show_progress_bar=show_progress)
    # Ensure list of 1D arrays
    if isinstance(embeddings, np.ndarray) and embeddings.ndim == 2:
        return [embeddings[i] for i in range(embeddings.shape[0])]
    return [np.array(e) for e in embeddings]


def compute_embedding(text: str, model_name: str | None = None) -> NDArray[Any]:
    """Compute embedding for a single text string.

    Returns:
        1D numpy array of shape (embedding_dim,).
    """
    result = compute_embeddings([text], model_name=model_name)
    if not result:
        raise ValueError("Empty embedding result")
    return result[0]


def get_embedding_dim(model_name: str | None = None) -> int:
    """Get the dimensionality of the embedding model."""
    model = _get_model(model_name)
    return model.get_sentence_embedding_dimension()
