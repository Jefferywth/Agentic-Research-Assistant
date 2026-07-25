"""Web utility functions for HTTP requests."""

from __future__ import annotations

import logging

import httpx

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT = 15.0


async def fetch_text(url: str, timeout: float = DEFAULT_TIMEOUT) -> str | None:
    """Fetch text content from a URL.

    Args:
        url: The URL to fetch.
        timeout: Request timeout in seconds.

    Returns:
        Response text, or None on failure.
    """
    try:
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            response = await client.get(url)
            response.raise_for_status()
            content_type = response.headers.get("content-type", "")
            if "text" in content_type or "json" in content_type or "xml" in content_type:
                return response.text
            logger.warning("Unexpected content-type for %s: %s", url, content_type)
            return response.text
    except httpx.TimeoutException:
        logger.warning("Timeout fetching %s", url)
        return None
    except httpx.HTTPStatusError as e:
        logger.warning("HTTP error fetching %s: %d", url, e.response.status_code)
        return None
    except Exception as e:
        logger.warning("Error fetching %s: %s", url, e)
        return None


async def check_url(url: str, timeout: float = 5.0) -> bool:
    """Check if a URL is reachable.

    Returns:
        True if the URL returns a successful status code.
    """
    try:
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            response = await client.head(url)
            return response.is_success
    except Exception:
        return False
