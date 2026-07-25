"""Text chunking strategies for paper content.

Supports fixed-size token-based chunking and paragraph-aware chunking,
each preserving paper metadata in every chunk.
"""

from __future__ import annotations

import logging
import re
from typing import Any

import tiktoken

from backend.schemas import PaperChunk

logger = logging.getLogger(__name__)

DEFAULT_ENCODING = "cl100k_base"
DEFAULT_CHUNK_SIZE = 512
DEFAULT_CHUNK_OVERLAP = 64


def _count_tokens(text: str, encoding_name: str = DEFAULT_ENCODING) -> int:
    """Approximate token count using tiktoken."""
    try:
        enc = tiktoken.get_encoding(encoding_name)
        return len(enc.encode(text))
    except Exception:
        # Fallback: rough character-based estimate
        return len(text) // 4


def chunk_fixed_size(
    text: str,
    paper_id: str,
    title: str,
    section: str = "",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    encoding_name: str = DEFAULT_ENCODING,
) -> list[PaperChunk]:
    """Split text into fixed-size chunks with overlap.

    Args:
        text: The text to chunk.
        paper_id: Paper identifier for metadata.
        title: Paper title.
        section: Section name (if available).
        chunk_size: Target tokens per chunk.
        chunk_overlap: Tokens of overlap between chunks.
        encoding_name: tiktoken encoding name.

    Returns:
        List of PaperChunk objects.
    """
    if not text.strip():
        return []

    try:
        enc = tiktoken.get_encoding(encoding_name)
        tokens = enc.encode(text)
    except Exception:
        # Fallback: split by characters
        tokens = list(text)

    chunks: list[PaperChunk] = []
    start = 0

    if chunk_size <= 0:
        chunk_size = DEFAULT_CHUNK_SIZE

    # Ensure we make forward progress (guard against overlap >= chunk_size)
    step = max(chunk_size - chunk_overlap, 1)

    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunk_tokens = tokens[start:end]

        try:
            chunk_text = enc.decode(chunk_tokens)
        except Exception:
            chunk_text = "".join(chunk_tokens)

        chunk_id = f"{paper_id}_chunk_{len(chunks)}"
        chunks.append(
            PaperChunk(
                chunk_id=chunk_id,
                paper_id=paper_id,
                title=title,
                section=section,
                text=chunk_text.strip(),
                token_count=len(chunk_tokens),
            )
        )

        if end >= len(tokens):
            break

        start += step

    logger.debug(
        "Fixed-size chunking: %d chunks from %s (size=%d, overlap=%d)",
        len(chunks),
        paper_id,
        chunk_size,
        chunk_overlap,
    )
    return chunks


def chunk_paragraph(
    text: str,
    paper_id: str,
    title: str,
    section: str = "",
    max_tokens: int = DEFAULT_CHUNK_SIZE,
    min_tokens: int = 50,
    encoding_name: str = DEFAULT_ENCODING,
) -> list[PaperChunk]:
    """Split text by paragraphs, merging short paragraphs up to max_tokens.

    Args:
        text: The text to chunk.
        paper_id: Paper identifier.
        title: Paper title.
        section: Section name.
        max_tokens: Maximum tokens per chunk.
        min_tokens: Minimum tokens per chunk (merge below this).
        encoding_name: tiktoken encoding name.

    Returns:
        List of PaperChunk objects.
    """
    if not text.strip():
        return []

    # Split on double newlines (paragraph breaks)
    raw_paragraphs = re.split(r"\n\s*\n", text.strip())
    paragraphs = [p.strip() for p in raw_paragraphs if p.strip()]

    if not paragraphs:
        return []

    merged: list[str] = []
    current = ""

    for para in paragraphs:
        combined = (current + "\n\n" + para).strip() if current else para

        if current and _count_tokens(combined, encoding_name) > max_tokens:
            merged.append(current)
            current = para
        else:
            current = combined

    if current:
        merged.append(current)

    # Handle single oversized paragraphs by falling back to fixed-size
    final_chunks: list[PaperChunk] = []
    for para in merged:
        para_tokens = _count_tokens(para, encoding_name)
        if para_tokens > max_tokens and para_tokens > min_tokens * 2:
            # Oversized paragraph: sub-chunk it
            sub_chunks = chunk_fixed_size(
                para,
                paper_id=paper_id,
                title=title,
                section=section,
                chunk_size=max_tokens,
                chunk_overlap=0,
                encoding_name=encoding_name,
            )
            final_chunks.extend(sub_chunks)
        else:
            chunk_id = f"{paper_id}_chunk_{len(final_chunks)}"
            final_chunks.append(
                PaperChunk(
                    chunk_id=chunk_id,
                    paper_id=paper_id,
                    title=title,
                    section=section,
                    text=para,
                    token_count=para_tokens,
                )
            )

    logger.debug(
        "Paragraph chunking: %d chunks from %s", len(final_chunks), paper_id
    )
    return final_chunks


def chunk_paper(
    text: str,
    paper_id: str,
    title: str,
    strategy: str = "paragraph",
    section: str = "",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    encoding_name: str = DEFAULT_ENCODING,
) -> list[PaperChunk]:
    """Chunk paper text using the specified strategy.

    Args:
        text: Full paper text.
        paper_id: Paper identifier.
        title: Paper title.
        strategy: One of "fixed", "paragraph".
        section: Section label.
        chunk_size: Target tokens per chunk.
        chunk_overlap: Overlap tokens (fixed strategy only).
        encoding_name: tiktoken encoding.

    Returns:
        List of PaperChunk objects.
    """
    if strategy == "fixed":
        return chunk_fixed_size(
            text,
            paper_id=paper_id,
            title=title,
            section=section,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            encoding_name=encoding_name,
        )
    elif strategy == "paragraph":
        return chunk_paragraph(
            text,
            paper_id=paper_id,
            title=title,
            section=section,
            max_tokens=chunk_size,
            encoding_name=encoding_name,
        )
    else:
        logger.warning("Unknown chunking strategy '%s', using paragraph", strategy)
        return chunk_paragraph(
            text,
            paper_id=paper_id,
            title=title,
            section=section,
            max_tokens=chunk_size,
            encoding_name=encoding_name,
        )
