"""Abstract base class for LLM providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseLLMClient(ABC):
    """Abstract interface for LLM providers.

    Implementations must support at least:
    - Free-form text generation.
    - JSON-mode generation (structured output).
    """

    @abstractmethod
    def generate(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> str:
        """Send messages and return the text response.

        Args:
            messages: OpenAI-format message list.
            temperature: Sampling temperature.
            max_tokens: Maximum tokens in the response.

        Returns:
            Generated text string.
        """
        ...

    @abstractmethod
    def generate_json(
        self,
        messages: list[dict[str, str]],
        schema_hint: str = "",
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        """Send messages and return a parsed JSON response.

        Args:
            messages: OpenAI-format message list.
            schema_hint: Description of expected JSON structure.
            temperature: Sampling temperature (low for deterministic JSON).

        Returns:
            Parsed JSON dictionary.
        """
        ...

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the model identifier used by this client."""
        ...

    def count_tokens(self, text: str) -> int:
        """Approximate token count. Override for provider-specific counting."""
        # Rough estimate: ~4 chars per token
        return len(text) // 4
