"""Tests for citation extraction and evaluation."""

from __future__ import annotations

from backend.evaluation.citation_eval import CitationEvaluator, extract_citations
from backend.evaluation.metrics import (
    citation_accuracy,
    retrieval_precision_at_k,
    retrieval_recall_at_k,
    tool_success_rate,
    unsupported_claim_rate,
)


class TestExtractCitations:
    def test_extracts_arxiv_citations(self):
        text = "Agents show planning abilities [arxiv:1234.56789] and tool use [arxiv:2345.67890]."
        citations = extract_citations(text)
        assert "arxiv:1234.56789" in citations
        assert "arxiv:2345.67890" in citations

    def test_handles_versioned_ids(self):
        text = "Recent work [arxiv:1234.56789v2] shows improvement."
        citations = extract_citations(text)
        assert "arxiv:1234.56789v2" in citations

    def test_deduplicates_citations(self):
        text = "Paper A [arxiv:1234.56789] and Paper B [arxiv:1234.56789]."
        citations = extract_citations(text)
        assert len(citations) == 1

    def test_no_citations(self):
        text = "This is plain text without any citations."
        assert extract_citations(text) == []

    def test_handles_old_id_format(self):
        text = "Classic result [arxiv:quant-ph/0201082]."
        citations = extract_citations(text)
        assert "arxiv:quant-ph/0201082" in citations


class TestMetrics:
    def test_recall_at_k_all_relevant(self):
        recall = retrieval_recall_at_k(
            retrieved_ids=["a", "b", "c"],
            relevant_ids={"a", "b", "c"},
            k=3,
        )
        assert recall == 1.0

    def test_recall_at_k_partial(self):
        recall = retrieval_recall_at_k(
            retrieved_ids=["a", "b", "c", "d"],
            relevant_ids={"a", "c", "e"},
            k=3,
        )
        assert recall == 2 / 3

    def test_recall_at_k_no_relevant(self):
        recall = retrieval_recall_at_k(
            retrieved_ids=["a", "b"],
            relevant_ids=set(),
            k=5,
        )
        assert recall == 0.0

    def test_precision_at_k(self):
        precision = retrieval_precision_at_k(
            retrieved_ids=["a", "b", "c", "d", "e"],
            relevant_ids={"a", "b", "f"},
            k=3,
        )
        assert precision == 2 / 3

    def test_precision_at_k_empty(self):
        precision = retrieval_precision_at_k([], {"a"}, 5)
        assert precision == 0.0

    def test_citation_accuracy_all_valid(self):
        accuracy = citation_accuracy(
            cited_ids=["arxiv:1", "arxiv:2"],
            indexed_ids={"arxiv:1", "arxiv:2", "arxiv:3"},
        )
        assert accuracy == 1.0

    def test_citation_accuracy_with_evidence_filter(self):
        accuracy = citation_accuracy(
            cited_ids=["arxiv:1", "arxiv:2"],
            indexed_ids={"arxiv:1", "arxiv:2", "arxiv:3"},
            evidence_ids={"arxiv:1"},
        )
        assert accuracy == 0.5

    def test_citation_accuracy_empty(self):
        accuracy = citation_accuracy([], {"arxiv:1"})
        assert accuracy == 0.0

    def test_unsupported_claim_rate(self):
        rate = unsupported_claim_rate(total_claims=10, unsupported_claims=3)
        assert rate == 0.3

    def test_unsupported_claim_rate_zero(self):
        rate = unsupported_claim_rate(total_claims=0, unsupported_claims=0)
        assert rate == 0.0

    def test_tool_success_rate(self):
        rate = tool_success_rate(total_calls=20, successful_calls=18)
        assert rate == 0.9

    def test_tool_success_rate_empty(self):
        rate = tool_success_rate(total_calls=0, successful_calls=0)
        assert rate == 0.0


class TestCitationEvaluator:
    def test_evaluate_empty_report(self):
        evaluator = CitationEvaluator(indexed_paper_ids={"arxiv:1"})
        result = evaluator.evaluate("")
        assert result["num_citations"] == 0

    def test_evaluate_valid_citations(self):
        evaluator = CitationEvaluator(
            indexed_paper_ids={"arxiv:1234.56789", "arxiv:2345.67890"}
        )
        text = "Claim one [arxiv:1234.56789]. Claim two [arxiv:2345.67890]."
        result = evaluator.evaluate(text)
        assert result["num_citations"] == 2
        assert result["citation_accuracy"] == 1.0

    def test_evaluate_invalid_citations(self):
        evaluator = CitationEvaluator(indexed_paper_ids={"arxiv:9999.99999"})
        text = "Claim [arxiv:1234.56789]."
        result = evaluator.evaluate(text)
        assert result["citation_accuracy"] < 1.0
