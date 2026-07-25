"""Citation accuracy evaluation."""

from __future__ import annotations

import logging
import re
from typing import Any

from backend.evaluation.metrics import citation_accuracy

logger = logging.getLogger(__name__)

ARXIV_CITATION_PATTERN = re.compile(r"arxiv:(\d+\.\d+[v\d]*|[\w.-]+/\d+[v\d]*)")


def extract_citations(text: str) -> list[str]:
    """Extract arXiv citation IDs from text.

    Matches patterns like [arxiv:1234.56789], arxiv:1234.56789, etc.

    Args:
        text: Report or answer text.

    Returns:
        List of unique citation paper IDs with 'arxiv:' prefix.
    """
    matches = ARXIV_CITATION_PATTERN.findall(text)
    unique = []
    seen = set()
    for m in matches:
        paper_id = f"arxiv:{m}"
        if paper_id not in seen:
            seen.add(paper_id)
            unique.append(paper_id)
    return unique


class CitationEvaluator:
    """Evaluate citation accuracy in generated reports."""

    def __init__(self, indexed_paper_ids: set[str] | None = None):
        self.indexed_ids = indexed_paper_ids or set()

    def evaluate(
        self,
        report_text: str,
        evidence_paper_ids: set[str] | None = None,
    ) -> dict[str, Any]:
        """Evaluate citation accuracy in a report.

        Args:
            report_text: The generated report or answer text.
            evidence_paper_ids: Paper IDs present in retrieved evidence (optional).

        Returns:
            Dict with citation metrics.
        """
        cited_ids = extract_citations(report_text)

        if not cited_ids:
            return {
                "citation_accuracy": 0.0,
                "num_citations": 0,
                "notes": "No citations found in report.",
            }

        accuracy = citation_accuracy(
            cited_ids=cited_ids,
            indexed_ids=self.indexed_ids,
            evidence_ids=evidence_paper_ids,
        )

        valid = sum(
            1 for c in cited_ids
            if c in self.indexed_ids
            and (evidence_paper_ids is None or c in evidence_paper_ids)
        )

        return {
            "citation_accuracy": round(accuracy, 4),
            "num_citations": len(cited_ids),
            "valid_citations": valid,
            "invalid_citations": len(cited_ids) - valid,
            "cited_ids": cited_ids,
            "notes": f"{valid}/{len(cited_ids)} citations are valid",
        }
