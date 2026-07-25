"""Paper search endpoints."""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException
from arxiv import UnexpectedEmptyPageError

from backend.schemas import SearchRequest, SearchResponse
from backend.tools.arxiv_search import search_arxiv

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/papers/search", response_model=SearchResponse)
def search_papers(request: SearchRequest):
    """Search arXiv for papers matching the query."""
    if not request.query or not request.query.strip():
        raise HTTPException(status_code=400, detail="Query must not be empty")

    try:
        papers = search_arxiv(
            query=request.query,
            max_results=request.max_results,
        )
        return SearchResponse(papers=papers)
    except UnexpectedEmptyPageError as e:
        logger.warning("arXiv returned empty page for '%s': %s", request.query, e)
        return SearchResponse(papers=[])
    except Exception as e:
        logger.error("Search failed for '%s': %s", request.query, e)
        raise HTTPException(
            status_code=502,
            detail=f"arXiv search failed: {e}",
        )
