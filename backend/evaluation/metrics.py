"""Core evaluation metrics for retrieval and citation quality."""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def retrieval_recall_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    """Compute Recall@K: fraction of relevant documents retrieved in top-K.

    Args:
        retrieved_ids: List of retrieved document IDs in ranked order.
        relevant_ids: Set of all relevant document IDs for the query.
        k: Number of top results to consider.

    Returns:
        Recall@K value in [0, 1], or 0 if no relevant documents exist.
    """
    if not relevant_ids:
        return 0.0

    top_k = retrieved_ids[:k]
    retrieved_relevant = sum(1 for doc_id in top_k if doc_id in relevant_ids)
    return retrieved_relevant / len(relevant_ids)


def retrieval_precision_at_k(
    retrieved_ids: list[str],
    relevant_ids: set[str],
    k: int,
) -> float:
    """Compute Precision@K: fraction of top-K results that are relevant.

    Args:
        retrieved_ids: List of retrieved document IDs in ranked order.
        relevant_ids: Set of relevant document IDs.
        k: Number of top results to consider.

    Returns:
        Precision@K value in [0, 1].
    """
    if not retrieved_ids or k == 0:
        return 0.0

    top_k = retrieved_ids[:k]
    if not top_k:
        return 0.0

    retrieved_relevant = sum(1 for doc_id in top_k if doc_id in relevant_ids)
    return retrieved_relevant / len(top_k)


def citation_accuracy(
    cited_ids: list[str],
    indexed_ids: set[str],
    evidence_ids: set[str] | None = None,
) -> float:
    """Compute citation accuracy.

    A citation is accurate if:
    1. It refers to a paper in the indexed list.
    2. Optionally, the cited paper appears in retrieved evidence.

    Args:
        cited_ids: List of paper IDs cited in the generated report.
        indexed_ids: Set of paper IDs that are in the index.
        evidence_ids: Set of paper IDs that appear in retrieved evidence.

    Returns:
        Citation accuracy in [0, 1], or 0 if no citations.
    """
    if not cited_ids:
        return 0.0

    valid = 0
    for cid in cited_ids:
        if cid in indexed_ids:
            if evidence_ids is None or cid in evidence_ids:
                valid += 1

    return valid / len(cited_ids)


def unsupported_claim_rate(
    total_claims: int,
    unsupported_claims: int,
) -> float:
    """Compute the rate of unsupported claims.

    Args:
        total_claims: Total number of claims checked.
        unsupported_claims: Number of claims classified as unsupported.

    Returns:
        Unsupported claim rate in [0, 1], or 0 if no claims.
    """
    if total_claims == 0:
        return 0.0
    return unsupported_claims / total_claims


def tool_success_rate(
    total_calls: int,
    successful_calls: int,
) -> float:
    """Compute tool call success rate.

    Args:
        total_calls: Total number of tool calls made.
        successful_calls: Number of tool calls that succeeded.

    Returns:
        Success rate in [0, 1], or 0 if no calls.
    """
    if total_calls == 0:
        return 0.0
    return successful_calls / total_calls
