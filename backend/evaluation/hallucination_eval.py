"""Hallucination / unsupported claim detection evaluation."""

from __future__ import annotations

import logging
import re
from typing import Any

from backend.evaluation.metrics import unsupported_claim_rate

logger = logging.getLogger(__name__)


def split_into_sentences(text: str) -> list[str]:
    """Split text into sentences using regex."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in sentences if s.strip()]


def keyword_overlap_score(sentence: str, evidence_texts: list[str]) -> float:
    """Compute a simple keyword overlap score between a sentence and evidence.

    Args:
        sentence: A claim sentence.
        evidence_texts: List of evidence chunk texts.

    Returns:
        Overlap score in [0, 1].
    """
    sent_tokens = set(sentence.lower().split())
    if not sent_tokens:
        return 0.0

    # Remove common stopwords for better signal
    stopwords = {
        "the", "a", "an", "is", "are", "was", "were", "be", "been",
        "being", "have", "has", "had", "do", "does", "did", "will",
        "would", "could", "should", "may", "might", "shall", "can",
        "to", "of", "in", "for", "on", "with", "at", "by", "from",
        "as", "into", "through", "during", "before", "after", "above",
        "below", "between", "out", "off", "over", "under", "again",
        "further", "then", "once", "here", "there", "when", "where",
        "why", "how", "all", "each", "every", "both", "few", "more",
        "most", "other", "some", "such", "no", "nor", "not", "only",
        "own", "same", "so", "than", "too", "very", "just", "because",
        "and", "but", "or", "if", "while", "that", "this", "it", "its",
    }
    sent_tokens = sent_tokens - stopwords
    if not sent_tokens:
        return 0.0

    # Collect all tokens from evidence
    evidence_tokens = set()
    for et in evidence_texts:
        evidence_tokens.update(et.lower().split())
    evidence_tokens -= stopwords

    if not evidence_tokens:
        return 0.0

    overlap = sent_tokens & evidence_tokens
    return len(overlap) / len(sent_tokens)


class HallucinationEvaluator:
    """Evaluate unsupported claim rate in generated reports."""

    def __init__(self, threshold: float = 0.15):
        self.threshold = threshold

    def evaluate(
        self,
        report_text: str,
        evidence_texts: list[str],
    ) -> dict[str, Any]:
        """Evaluate the report for unsupported claims.

        Splits the report into sentences and checks each against
        available evidence via keyword overlap. Sentences with overlap
        below the threshold are flagged as potentially unsupported.

        Args:
            report_text: Generated report text.
            evidence_texts: List of evidence chunk texts.

        Returns:
            Dict with hallucination metrics.
        """
        if not report_text.strip():
            return {
                "unsupported_claim_rate": 0.0,
                "total_sentences": 0,
                "unsupported_sentences": 0,
                "notes": "Empty report.",
            }

        sentences = split_into_sentences(report_text)

        if not sentences:
            return {
                "unsupported_claim_rate": 0.0,
                "total_sentences": 0,
                "unsupported_sentences": 0,
                "notes": "No sentences found.",
            }

        unsupported_count = 0
        sentence_scores: list[dict[str, Any]] = []

        for sent in sentences:
            if len(sent) < 20:
                # Very short sentences (headings, list items) are not checked
                continue

            score = keyword_overlap_score(sent, evidence_texts) if evidence_texts else 0.0
            is_unsupported = score < self.threshold

            if is_unsupported:
                unsupported_count += 1

            sentence_scores.append({
                "sentence": sent[:100],
                "overlap_score": round(score, 4),
                "unsupported": is_unsupported,
            })

        rate = unsupported_claim_rate(len(sentence_scores), unsupported_count)

        return {
            "unsupported_claim_rate": round(rate, 4),
            "total_sentences": len(sentence_scores),
            "unsupported_sentences": unsupported_count,
            "threshold": self.threshold,
            "sentence_scores": sentence_scores[:20],
            "notes": f"{unsupported_count}/{len(sentence_scores)} sentences below overlap threshold {self.threshold}",
        }
