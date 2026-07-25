"""arXiv paper search using the arxiv Python package."""

from __future__ import annotations

import logging

import arxiv

from backend.schemas import Paper

logger = logging.getLogger(__name__)

BASE_ARXIV_PDF_URL = "https://arxiv.org/pdf"


def _normalize_arxiv_result(result: arxiv.Result) -> Paper:
    """Convert an arxiv.Result into our Paper schema."""
    paper_id = f"arxiv:{result.get_short_id()}"
    return Paper(
        paper_id=paper_id,
        title=result.title.strip(),
        authors=[a.name for a in result.authors],
        abstract=result.summary.strip(),
        published=result.published.strftime("%Y-%m-%d"),
        url=result.entry_id,
        pdf_url=result.pdf_url or f"{BASE_ARXIV_PDF_URL}/{paper_id.split(':')[1]}",
        source="arxiv",
        categories=result.categories,
        metadata={
            "doi": result.doi or "",
            "comment": result.comment or "",
            "journal_ref": result.journal_ref or "",
            "primary_category": str(result.primary_category) if result.primary_category else "",
        },
    )


def search_arxiv(
    query: str,
    max_results: int = 10,
    sort_by: arxiv.SortCriterion = arxiv.SortCriterion.Relevance,
) -> list[Paper]:
    """Search arXiv and return normalized Paper objects.

    Args:
        query: arXiv search query.
        max_results: Maximum number of results (1-100).
        sort_by: Sort criterion (Relevance, LastUpdatedDate, SubmittedDate).

    Returns:
        List of Paper objects.

    Raises:
        arxiv.UnexpectedEmptyPageError: If arXiv returns an unexpected response.
        Exception: For network or other errors.
    """
    if not query or not query.strip():
        logger.warning("Empty query provided to search_arxiv")
        return []

    logger.info("Searching arXiv for: '%s' (max=%d)", query, max_results)

    client = arxiv.Client(
        page_size=min(max_results, 100),
        delay_seconds=3,
        num_retries=3,
    )

    search = arxiv.Search(
        query=query.strip(),
        max_results=max(max_results, 1),
        sort_by=sort_by,
    )

    papers: list[Paper] = []
    try:
        for result in client.results(search):
            try:
                paper = _normalize_arxiv_result(result)
                papers.append(paper)
            except Exception as e:
                logger.warning("Failed to normalize arXiv result: %s", e)
                continue
    except Exception as e:
        logger.error("arXiv search failed for query '%s': %s", query, e)
        raise

    logger.info("arXiv search returned %d papers for '%s'", len(papers), query)
    return papers
