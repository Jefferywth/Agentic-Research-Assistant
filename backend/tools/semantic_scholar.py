"""Semantic Scholar API wrapper.

Optional: only used if SEMANTIC_SCHOLAR_API_KEY environment variable is set.
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

from backend.config import settings

logger = logging.getLogger(__name__)

BASE_URL = "https://api.semanticscholar.org/graph/v1"
TIMEOUT = 15.0


def _client() -> httpx.AsyncClient | None:
    """Return an async client if an API key is configured."""
    if not settings.semantic_scholar_api_key:
        return None
    return httpx.AsyncClient(
        base_url=BASE_URL,
        headers={"x-api-key": settings.semantic_scholar_api_key},
        timeout=TIMEOUT,
    )


async def search_papers(query: str, limit: int = 10) -> list[dict[str, Any]]:
    """Search papers via Semantic Scholar.

    Returns an empty list if no API key is configured.
    """
    client = _client()
    if client is None:
        logger.info("Semantic Scholar API key not configured; skipping search")
        return []

    try:
        response = await client.get(
            "/paper/search",
            params={"query": query, "limit": limit, "fields": "title,abstract,authors,year,url,externalIds"},
        )
        response.raise_for_status()
        data = response.json()
        papers = data.get("data", [])
        logger.info("Semantic Scholar returned %d papers for '%s'", len(papers), query)
        return papers
    except Exception as e:
        logger.warning("Semantic Scholar search failed: %s", e)
        return []
    finally:
        await client.aclose()
