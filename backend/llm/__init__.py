"""LLM provider abstraction package."""

from __future__ import annotations

from backend.llm.base import BaseLLMClient
from backend.llm.openai_compatible import OpenAICompatibleClient
from backend.config import settings


def get_llm_client() -> BaseLLMClient:
    """Factory: return the configured LLM client.

    Currently only supports 'openai_compatible' provider, which works with
    OpenAI, DeepSeek, Qwen, and any OpenAI-compatible endpoint.
    """
    provider = settings.llm_provider

    if provider in ("openai_compatible", "deepseek", "qwen"):
        return OpenAICompatibleClient(
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            model=settings.llm_model,
        )
    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")


__all__ = ["BaseLLMClient", "OpenAICompatibleClient", "get_llm_client"]
