"""PDF parsing using PyMuPDF."""

from __future__ import annotations

import logging
from io import BytesIO
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger(__name__)

MAX_PDF_SIZE = 50 * 1024 * 1024  # 50 MB
PDF_DOWNLOAD_TIMEOUT = 30.0


class ParseResult:
    """Result of a PDF parse operation."""

    def __init__(
        self,
        text: str,
        success: bool = True,
        error: str = "",
        page_count: int = 0,
    ):
        self.text = text
        self.success = success
        self.error = error
        self.page_count = page_count


def parse_pdf_from_file(path: str | Path, page_limit: int = 50) -> ParseResult:
    """Parse a PDF file and extract text.

    Args:
        path: Path to the PDF file.
        page_limit: Maximum number of pages to parse.

    Returns:
        ParseResult with extracted text.
    """
    import fitz  # PyMuPDF

    path = Path(path)
    if not path.exists():
        return ParseResult("", success=False, error=f"File not found: {path}")

    if path.stat().st_size > MAX_PDF_SIZE:
        return ParseResult("", success=False, error=f"PDF too large: {path.stat().st_size} bytes")

    try:
        doc = fitz.open(str(path))
        text_parts: list[str] = []
        page_count = min(len(doc), page_limit)
        for i in range(page_count):
            page = doc[i]
            text_parts.append(page.get_text())
        doc.close()
        text = "\n".join(text_parts).strip()
        logger.info("Parsed PDF %s: %d pages, %d chars", path.name, page_count, len(text))
        return ParseResult(text=text, success=True, page_count=page_count)
    except Exception as e:
        logger.error("Failed to parse PDF %s: %s", path, e)
        return ParseResult("", success=False, error=str(e))


def parse_pdf_from_url(pdf_url: str, page_limit: int = 50) -> ParseResult:
    """Download a PDF from a URL and parse it.

    Args:
        pdf_url: URL to the PDF.
        page_limit: Maximum number of pages to parse.

    Returns:
        ParseResult with extracted text.
    """
    try:
        response = httpx.get(pdf_url, timeout=PDF_DOWNLOAD_TIMEOUT, follow_redirects=True)
        response.raise_for_status()

        content = response.content
        if len(content) > MAX_PDF_SIZE:
            return ParseResult("", success=False, error=f"PDF too large: {len(content)} bytes")

        import fitz

        doc = fitz.open(stream=BytesIO(content), filetype="pdf")
        text_parts: list[str] = []
        page_count = min(len(doc), page_limit)
        for i in range(page_count):
            page = doc[i]
            text_parts.append(page.get_text())
        doc.close()
        text = "\n".join(text_parts).strip()
        logger.info("Parsed PDF from %s: %d pages, %d chars", pdf_url, page_count, len(text))
        return ParseResult(text=text, success=True, page_count=page_count)
    except Exception as e:
        logger.error("Failed to parse PDF from URL %s: %s", pdf_url, e)
        return ParseResult("", success=False, error=str(e))
