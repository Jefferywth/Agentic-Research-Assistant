#!/usr/bin/env python
"""Run evaluation suite for retrieval, citation, and hallucination metrics.

Usage:
    python -m backend.evaluation.run_eval --eval-file data/sample_eval_set.json --top-k 5
    python -m backend.evaluation.run_eval --eval-file data/sample_eval_set.json --top-k 10 --verbose
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from backend.config import settings
from backend.evaluation.citation_eval import CitationEvaluator, extract_citations
from backend.evaluation.hallucination_eval import HallucinationEvaluator
from backend.evaluation.judge import LLMJudge
from backend.evaluation.metrics import tool_success_rate
from backend.evaluation.retrieval_eval import RetrievalEvaluator
from backend.logging_config import setup_logging
from backend.retrieval.hybrid_retriever import HybridRetriever
from backend.tools.paper_store import PaperStore

setup_logging()
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Run evaluation suite")
    parser.add_argument("--eval-file", type=str, default="data/sample_eval_set.json", help="Path to eval JSON")
    parser.add_argument("--top-k", type=int, default=5, help="K for Recall/Precision@K")
    parser.add_argument("--verbose", action="store_true", help="Print detailed results")
    args = parser.parse_args()

    print("=" * 60)
    print("Agentic Research Assistant — Evaluation Suite")
    print("=" * 60)

    overall_start = time.time()

    # Check for indexed papers
    store = PaperStore()
    all_chunks = store.get_all_chunks()
    all_paper_ids = {p.paper_id for p in store.list_papers()}

    # Build retriever if we have chunks
    retriever = HybridRetriever()
    if all_chunks:
        retriever.add_chunks(all_chunks)
        print(f"\nLoaded {len(all_chunks)} chunks, {len(all_paper_ids)} papers")
    else:
        print("\nNo indexed papers found. Run build_index.py first or add papers manually.")
        print("Evaluation will use empty indexes (metrics will be 0).")

    # 1. Retrieval Evaluation
    print("\n--- Retrieval Evaluation ---")
    eval_path = Path(args.eval_file)
    if not eval_path.exists():
        print(f"  Eval file not found: {args.eval_file}")
        eval_data = []
    else:
        with open(eval_path) as f:
            eval_data = json.load(f)
        print(f"  Loaded {len(eval_data)} eval samples")

    if all_chunks:
        r_eval = RetrievalEvaluator(retriever=retriever)
        retrieval_results = r_eval.evaluate(eval_data, top_k=args.top_k)
    else:
        retrieval_results = {
            "retrieval_recall_at_k": 0.0,
            "retrieval_precision_at_k": 0.0,
            "num_queries": 0,
            "notes": "No indexed chunks available.",
        }

    print(f"  Recall@{args.top_k}:    {retrieval_results['retrieval_recall_at_k']:.4f}")
    print(f"  Precision@{args.top_k}: {retrieval_results['retrieval_precision_at_k']:.4f}")
    print(f"  Queries evaluated: {retrieval_results['num_queries']}")

    # 2. Citation Accuracy (estimate from sample report)
    print("\n--- Citation Evaluation ---")
    sample_report = _generate_sample_report()
    citations = extract_citations(sample_report)
    print(f"  Found {len(citations)} citations in sample report")

    cit_eval = CitationEvaluator(indexed_paper_ids=all_paper_ids)
    citation_results = cit_eval.evaluate(
        report_text=sample_report,
        evidence_paper_ids=all_paper_ids if all_paper_ids else None,
    )
    print(f"  Citation accuracy: {citation_results['citation_accuracy']:.4f}")
    print(f"  Valid: {citation_results['valid_citations']}/{citation_results['num_citations']}")

    # 3. Hallucination Evaluation
    print("\n--- Hallucination Evaluation ---")
    evidence_texts = [c.text for c in all_chunks[:20]] if all_chunks else []
    h_eval = HallucinationEvaluator(threshold=0.15)
    hallucination_results = h_eval.evaluate(sample_report, evidence_texts)
    print(f"  Unsupported claim rate: {hallucination_results['unsupported_claim_rate']:.4f}")
    print(f"  Unsupported: {hallucination_results['unsupported_sentences']}/{hallucination_results['total_sentences']}")

    # 4. Tool Success Rate (from agent trace)
    print("\n--- Tool Success Rate ---")
    tool_results = {"tool_success_rate": 0.0, "notes": "No agent trace available. Run a research task to populate."}

    total_time = time.time() - overall_start

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"  Retrieval Recall@{args.top_k}:    {retrieval_results['retrieval_recall_at_k']:.4f}")
    print(f"  Retrieval Precision@{args.top_k}: {retrieval_results['retrieval_precision_at_k']:.4f}")
    print(f"  Citation Accuracy:              {citation_results['citation_accuracy']:.4f}")
    print(f"  Unsupported Claim Rate:         {hallucination_results['unsupported_claim_rate']:.4f}")
    print(f"  Tool Success Rate:              {tool_results['tool_success_rate']:.4f}")
    print(f"  Total time:                     {total_time:.2f}s")
    print(f"  Notes: {retrieval_results.get('notes', '')}")
    if hallucination_results.get("notes"):
        print(f"  {hallucination_results['notes']}")

    # Write results
    results = {
        "retrieval_recall_at_k": retrieval_results["retrieval_recall_at_k"],
        "retrieval_precision_at_k": retrieval_results["retrieval_precision_at_k"],
        "citation_accuracy": citation_results["citation_accuracy"],
        "unsupported_claim_rate": hallucination_results["unsupported_claim_rate"],
        "tool_success_rate": tool_results["tool_success_rate"],
        "latency_seconds": round(total_time, 3),
        "notes": f"k={args.top_k}, {retrieval_results['num_queries']} queries, {hallucination_results['total_sentences']} sentences checked",
    }

    output_path = Path("data/eval_results.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_path}")


def _generate_sample_report() -> str:
    """Generate a sample report text with citations for evaluation testing."""
    return """## Executive Summary
Recent advances in large language models have led to significant progress in autonomous agents [arxiv:1234.56789].
Multiple benchmarks have been proposed to evaluate agent capabilities [arxiv:2345.67890].

## Key Papers
The field has seen rapid development with several notable contributions [arxiv:3456.78901].
A comprehensive survey of LLM-based agents was conducted in recent work.

## Methods
Common approaches include ReAct prompting and tool-augmented learning [arxiv:1234.56789].
Memory mechanisms play a crucial role in agent performance [arxiv:2345.67890].

## Limitations
Current agents face challenges in long-horizon planning and reliable tool use.
Hallucination remains a significant issue in LLM-powered agents [arxiv:3456.78901].

## Conclusion
The field of LLM agents continues to evolve rapidly with new capabilities emerging regularly.
Further research is needed to address safety and reliability concerns."""


if __name__ == "__main__":
    main()
