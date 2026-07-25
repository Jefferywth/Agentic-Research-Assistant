"""LLM-based judge for evaluating answer quality.

Uses the configured LLM to evaluate:
- Answer correctness
- Faithfulness to evidence
- Citation relevance

This is optional: runs only if an LLM API key is available.
"""

from __future__ import annotations

import json
import logging
from typing import Any

logger = logging.getLogger(__name__)

JUDGE_SYSTEM_PROMPT = """You are an expert judge evaluating the quality of AI-generated research answers.

Evaluate the answer based on:
1. **Correctness**: Is the answer factually correct based on the evidence?
2. **Faithfulness**: Does the answer stay grounded in the provided evidence?
3. **Completeness**: Does the answer fully address the question?

Output a JSON object:
{
    "correctness_score": 0-5,
    "faithfulness_score": 0-5,
    "completeness_score": 0-5,
    "overall_score": 0-5,
    "explanation": "Brief explanation of the evaluation."
}"""

JUDGE_HUMAN_TEMPLATE = """## Question
{question}

## Evidence
{evidence_text}

## Generated Answer
{answer}

Evaluate the answer based on correctness, faithfulness, and completeness."""


class LLMJudge:
    """LLM-based judge for answer quality evaluation."""

    def __init__(self, llm_client: Any | None = None):
        self.llm = llm_client

    @property
    def available(self) -> bool:
        return self.llm is not None

    def evaluate(
        self,
        question: str,
        answer: str,
        evidence_text: str,
    ) -> dict[str, Any]:
        """Evaluate answer quality using the LLM judge.

        Returns a dict with scores and explanation, or a default
        evaluation if no LLM is available.
        """
        if not self.available:
            return {
                "correctness_score": 0,
                "faithfulness_score": 0,
                "completeness_score": 0,
                "overall_score": 0,
                "explanation": "LLM judge not available (no API key configured).",
            }

        try:
            messages = [
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": JUDGE_HUMAN_TEMPLATE.format(
                        question=question,
                        evidence_text=evidence_text[:4000],
                        answer=answer[:2000],
                    ),
                },
            ]

            result = self.llm.generate_json(messages, schema_hint="evaluation scores")
            return {
                "correctness_score": result.get("correctness_score", 0),
                "faithfulness_score": result.get("faithfulness_score", 0),
                "completeness_score": result.get("completeness_score", 0),
                "overall_score": result.get("overall_score", 0),
                "explanation": result.get("explanation", ""),
            }
        except Exception as e:
            logger.warning("LLM judge failed: %s", e)
            return {
                "correctness_score": 0,
                "faithfulness_score": 0,
                "completeness_score": 0,
                "overall_score": 0,
                "explanation": f"LLM judge error: {e}",
            }
