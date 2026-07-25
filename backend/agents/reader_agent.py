"""Reader agent: reads paper abstracts and optional PDFs, creates chunks."""

from __future__ import annotations

import logging
import time
from typing import Any

from backend.agents.state import ResearchState, record_trace
from backend.retrieval.chunking import chunk_paper
from backend.schemas import PaperChunk
from backend.tools.pdf_parser import parse_pdf_from_url

logger = logging.getLogger(__name__)


def reader_agent_node(state: ResearchState, **kwargs: Any) -> ResearchState:
    """Read paper abstracts (and PDFs if enabled) and create chunks.

    For each paper in state, this node:
    1. Chunks the abstract.
    2. If include_pdf is True, tries to download and parse the PDF.
    3. Collects all chunks into state['chunks'].
    """
    start = time.time()
    agent_name = "reader_agent"
    papers = state.get("papers", [])
    include_pdf = state.get("include_pdf", False)

    logger.info("ReaderAgent: reading %d papers (pdf=%s)", len(papers), include_pdf)

    all_chunks: list[PaperChunk] = []

    for paper_dict in papers:
        paper_id = paper_dict.get("paper_id", "unknown")
        title = paper_dict.get("title", "")
        abstract = paper_dict.get("abstract", "")

        # Always chunk the abstract
        if abstract:
            abstract_chunks = chunk_paper(
                text=abstract,
                paper_id=paper_id,
                title=title,
                section="abstract",
                strategy="paragraph",
            )
            all_chunks.extend(abstract_chunks)
            logger.debug("ReaderAgent: chunked abstract of %s → %d chunks", paper_id, len(abstract_chunks))

        # Optionally parse PDF
        if include_pdf:
            pdf_url = paper_dict.get("pdf_url", "")
            if pdf_url:
                try:
                    result = parse_pdf_from_url(pdf_url, page_limit=10)
                    if result.success and result.text:
                        pdf_chunks = chunk_paper(
                            text=result.text,
                            paper_id=paper_id,
                            title=title,
                            section="full_text",
                            strategy="paragraph",
                        )
                        all_chunks.extend(pdf_chunks)
                        logger.debug(
                            "ReaderAgent: parsed PDF %s → %d chunks (%d pages)",
                            paper_id,
                            len(pdf_chunks),
                            result.page_count,
                        )
                    else:
                        logger.warning("ReaderAgent: PDF parse failed for %s: %s", paper_id, result.error)
                except Exception as e:
                    logger.warning("ReaderAgent: PDF error for %s: %s", paper_id, e)
                    state["errors"].append(f"reader_agent: PDF {paper_id}: {e}")

    state["chunks"] = [c.model_dump() for c in all_chunks]

    latency = time.time() - start
    record_trace(
        state,
        agent_name=agent_name,
        action="read_papers",
        input_summary=f"{len(papers)} papers",
        output_summary=f"{len(all_chunks)} chunks created",
        latency_seconds=latency,
    )

    logger.info("ReaderAgent: created %d chunks from %d papers", len(all_chunks), len(papers))
    return state
