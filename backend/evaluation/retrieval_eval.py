"""Retrieval evaluation against a labeled eval set."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from backend.evaluation.metrics import retrieval_precision_at_k, retrieval_recall_at_k
from backend.retrieval.hybrid_retriever import HybridRetriever
from backend.schemas import PaperChunk

logger = logging.getLogger(__name__)


class RetrievalEvaluator:
    """Evaluate retrieval performance on a labeled dataset."""

    def __init__(self, retriever: HybridRetriever | None = None):
        self.retriever = retriever or HybridRetriever()

    def load_eval_set(self, path: str | Path) -> list[dict[str, Any]]:
        """Load evaluation samples from a JSON file.

        Expected format: list of dicts with keys:
            query, relevant_paper_ids, expected_keywords, answerable
        """
        path = Path(path)
        if not path.exists():
            logger.warning("Eval file not found: %s", path)
            return []

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        logger.info("Loaded %d eval samples from %s", len(data), path)
        return data

    def evaluate(
        self,
        eval_data: list[dict[str, Any]],
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Run retrieval evaluation over the dataset.

        Args:
            eval_data: List of eval samples with 'query' and 'relevant_paper_ids'.
            top_k: K value for Recall/Precision@K.

        Returns:
            Dict with aggregate metrics.
        """
        if not eval_data:
            return {
                "retrieval_recall_at_k": 0.0,
                "retrieval_precision_at_k": 0.0,
                "num_queries": 0,
                "notes": "No eval data provided.",
            }

        recalls: list[float] = []
        precisions: list[float] = []

        for sample in eval_data:
            query = sample.get("query", "")
            relevant_ids = set(sample.get("relevant_paper_ids", []))

            if not query or not relevant_ids:
                continue

            results = self.retriever.search(query, top_k=top_k)
            retrieved_ids = [r[0].paper_id for r in results]

            recall = retrieval_recall_at_k(retrieved_ids, relevant_ids, top_k)
            precision = retrieval_precision_at_k(retrieved_ids, relevant_ids, top_k)

            recalls.append(recall)
            precisions.append(precision)

        avg_recall = sum(recalls) / len(recalls) if recalls else 0.0
        avg_precision = sum(precisions) / len(precisions) if precisions else 0.0

        return {
            "retrieval_recall_at_k": round(avg_recall, 4),
            "retrieval_precision_at_k": round(avg_precision, 4),
            "num_queries": len(recalls),
            "notes": f"Evaluated {len(recalls)} queries at top_k={top_k}",
        }
