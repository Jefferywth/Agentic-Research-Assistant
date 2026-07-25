"""OpenAI-compatible LLM client.

Works with OpenAI, DeepSeek, Qwen, and any OpenAI-compatible endpoint.
"""

from __future__ import annotations

import logging
from typing import Any

import openai

from backend.llm.base import BaseLLMClient
from backend.llm.json_utils import extract_json

logger = logging.getLogger(__name__)


class OpenAICompatibleClient(BaseLLMClient):
    """Client for any OpenAI-compatible API.

    Configured via environment variables:
        OPENAI_API_KEY
        OPENAI_BASE_URL
        OPENAI_MODEL
    """

    def __init__(
        self,
        api_key: str = "",
        base_url: str = "",
        model: str = "",
        max_retries: int = 3,
        timeout: float = 60.0,
    ):
        self._api_key = api_key
        self._base_url = base_url
        self._model = model or "gpt-4o-mini"
        self._max_retries = max_retries
        self._timeout = timeout

        self._client = openai.OpenAI(
            api_key=self._api_key,
            base_url=self._base_url,
            max_retries=self._max_retries,
            timeout=self._timeout,
        )

    @property
    def model_name(self) -> str:
        return self._model

    def generate(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> str:
        """Send messages and return the text response."""
        logger.debug(
            "LLM generate: model=%s, messages=%d, temp=%.1f",
            self._model,
            len(messages),
            temperature,
        )
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            content = response.choices[0].message.content or ""
            logger.debug("LLM response received (%d chars)", len(content))
            return content
        except Exception as e:
            logger.error("LLM generate failed: %s", e)
            raise

    def generate_json(
        self,
        messages: list[dict[str, str]],
        schema_hint: str = "",
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        """Send messages and return a parsed JSON response.

        Uses response_format if the model supports it; otherwise falls back
        to prompting + JSON extraction.
        """
        logger.debug(
            "LLM generate_json: model=%s, messages=%d, schema_hint=%s",
            self._model,
            len(messages),
            schema_hint[:50] if schema_hint else "(none)",
        )

        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": 4096,
        }

        # Try structured output if a JSON schema is provided via hint
        # For general JSON mode, we rely on prompting + extraction
        try:
            response = self._client.chat.completions.create(**kwargs)
            content = response.choices[0].message.content or ""
        except Exception as e:
            logger.error("LLM generate_json failed: %s", e)
            raise

        parsed = extract_json(content)
        if parsed is None:
            logger.warning(
                "Failed to extract JSON from LLM response. Content starts with: %s",
                content[:100],
            )
            return {"_error": "json_parse_failed", "_raw": content[:500]}

        return parsed
