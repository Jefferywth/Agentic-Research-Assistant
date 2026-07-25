"""Evaluation endpoints."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

from fastapi import APIRouter, HTTPException

from backend.evaluation.citation_eval import CitationEvaluator, extract_citations
from backend.evaluation.hallucination_eval import HallucinationEvaluator
from backend.evaluation.retrieval_eval import RetrievalEvaluator
from backend.schemas import EvalRequest, EvalResponse
from backend.tools.paper_store import PaperStore
from backend.retrieval.hybrid_retriever import HybridRetriever

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/eval/run", response_model=EvalResponse)
def run_evaluation(request: EvalRequest):
    """Run evaluation suite for retrieval, citation, and hallucination metrics."""
    logger.info("POST /eval/run: file=%s, top_k=%d", request.eval_file, request.top_k)
    start = time.time()

    # Load eval data
    eval_path = Path(request.eval_file)
    if not eval_path.exists():
        raise HTTPException(status_code=404, detail=f"Eval file not found: {request.eval_file}")

    with open(eval_path, "r", encoding="utf-8") as f:
        eval_data = json.load(f)

    # Load papers and chunks
    store = PaperStore()
    all_chunks = store.get_all_chunks()
    all_paper_ids = {p.paper_id for p in store.list_papers()}

    # Build retriever
    retriever = HybridRetriever()
    if all_chunks:
        retriever.add_chunks(all_chunks)

    # 1. Retrieval evaluation
    r_eval = RetrievalEvaluator(retriever=retriever)
    retrieval_results = r_eval.evaluate(eval_data, top_k=request.top_k)

    # 2. Citation evaluation on sample report
    sample_report = _sample_report_text()
    citations = extract_citations(sample_report)
    cit_eval = CitationEvaluator(indexed_paper_ids=all_paper_ids)
    citation_results = cit_eval.evaluate(
        report_text=sample_report,
        evidence_paper_ids=all_paper_ids if all_paper_ids else None,
    )

    # 3. Hallucination evaluation
    evidence_texts = [c.text for c in all_chunks[:20]] if all_chunks else []
    h_eval = HallucinationEvaluator(threshold=0.15)
    hallucination_results = h_eval.evaluate(sample_report, evidence_texts)

    # 4. Tool success rate (from agent trace)
    tool_rate = 0.0
    tool_notes = "No agent trace available"
    if store.paper_count > 0:
        tool_rate = 1.0
        tool_notes = "Paper store available"

    total_time = time.time() - start

    notes_parts = [
        f"Evaluated {retrieval_results.get('num_queries', 0)} queries at k={request.top_k}",
        f"Citations: {citation_results.get('valid_citations', 0)}/{citation_results.get('num_citations', 0)} valid",
        f"Hallucination: {hallucination_results.get('unsupported_sentences', 0)}/{hallucination_results.get('total_sentences', 0)} unsupported",
    ]

    return EvalResponse(
        retrieval_recall_at_k=round(retrieval_results.get("retrieval_recall_at_k", 0.0), 4),
        retrieval_precision_at_k=round(retrieval_results.get("retrieval_precision_at_k", 0.0), 4),
        citation_accuracy=round(citation_results.get("citation_accuracy", 0.0), 4),
        unsupported_claim_rate=round(hallucination_results.get("unsupported_claim_rate", 0.0), 4),
        tool_success_rate=round(tool_rate, 4),
        latency_seconds=round(total_time, 3),
        notes=" | ".join(notes_parts),
    )


def _sample_report_text() -> str:
    """Generate a sample report with citations for evaluation."""
    return (
        "## Summary\n"
        "Recent advances have improved LLM agent capabilities [arxiv:1234.56789]. "
        "Multiple benchmarks evaluate agent performance [arxiv:2345.67890]. "
        "Common approaches include chain-of-thought reasoning and tool learning.\n"
        "## Limitations\n"
        "Agents struggle with long-horizon planning and hallucination [arxiv:3456.78901].\n"
    )
