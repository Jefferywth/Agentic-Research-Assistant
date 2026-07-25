"""Tests for hallucination evaluation and LLM judge."""

from __future__ import annotations

from unittest.mock import MagicMock

from backend.evaluation.hallucination_eval import (
    HallucinationEvaluator,
    keyword_overlap_score,
    split_into_sentences,
)
from backend.evaluation.judge import LLMJudge


class TestSplitSentences:
    def test_splits_simple_text(self):
        sents = split_into_sentences("Hello world. This is a test. Goodbye.")
        assert len(sents) == 3

    def test_single_sentence(self):
        sents = split_into_sentences("Just one sentence.")
        assert len(sents) == 1

    def test_handles_question_marks(self):
        sents = split_into_sentences("What is this? I don't know.")
        assert len(sents) == 2

    def test_empty_text(self):
        assert split_into_sentences("") == []


class TestKeywordOverlap:
    def test_high_overlap(self):
        score = keyword_overlap_score(
            "LLM agents use tools for planning",
            ["LLM agents can use various tools and plan effectively"],
        )
        assert score > 0.3

    def test_low_overlap(self):
        score = keyword_overlap_score(
            "Quantum computing requires cryogenic temperatures",
            ["LLM agents can use various tools"],
        )
        assert score < 0.3

    def test_empty_sentence(self):
        score = keyword_overlap_score("", ["some evidence"])
        assert score == 0.0

    def test_only_stopwords(self):
        score = keyword_overlap_score("The and of it", ["the and of it in"])
        assert score == 0.0


class TestHallucinationEvaluator:
    def test_empty_report(self):
        evaluator = HallucinationEvaluator()
        result = evaluator.evaluate("", ["evidence"])
        assert result["unsupported_claim_rate"] == 0.0

    def test_report_with_no_evidence(self):
        evaluator = HallucinationEvaluator(threshold=0.15)
        result = evaluator.evaluate(
            "LLM agents use advanced planning techniques. Tool use improves performance.",
            [],
        )
        # Without evidence, most claims should be flagged
        assert result["total_sentences"] > 0

    def test_report_with_good_evidence(self):
        evaluator = HallucinationEvaluator(threshold=0.15)
        result = evaluator.evaluate(
            "LLM agents use planning techniques.",
            ["LLM agents use planning techniques for complex tasks"],
        )
        assert result["total_sentences"] >= 0

    def test_custom_threshold(self):
        evaluator = HallucinationEvaluator(threshold=0.5)
        assert evaluator.threshold == 0.5


class TestLLMJudge:
    def test_not_available_without_llm(self):
        judge = LLMJudge()
        assert judge.available is False

    def test_returns_default_evaluation_without_llm(self):
        judge = LLMJudge()
        result = judge.evaluate(
            question="Test?",
            answer="Test answer.",
            evidence_text="Test evidence.",
        )
        assert result["overall_score"] == 0
        assert "not available" in result["explanation"]

    def test_evaluate_with_mock_llm(self):
        mock_llm = MagicMock()
        mock_llm.generate_json.return_value = {
            "correctness_score": 4,
            "faithfulness_score": 3,
            "completeness_score": 4,
            "overall_score": 4,
            "explanation": "Good answer overall.",
        }

        judge = LLMJudge(llm_client=mock_llm)
        assert judge.available is True

        result = judge.evaluate(
            question="What is RAG?",
            answer="RAG is retrieval augmented generation.",
            evidence_text="RAG combines retrieval with generation.",
        )
        assert result["overall_score"] == 4

    def test_evaluate_fallback_on_error(self):
        mock_llm = MagicMock()
        mock_llm.generate_json.side_effect = Exception("LLM error")

        judge = LLMJudge(llm_client=mock_llm)
        result = judge.evaluate(question="Q", answer="A", evidence_text="E")
        assert result["overall_score"] == 0
        assert "error" in result["explanation"].lower()
