"""Application configuration via environment variables."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings:
    # ── LLM Provider ───────────────────────────────────────────────────────
    # Options: openai_compatible, deepseek, qwen, or any name
    # All providers use the same OPENAI_* variables below — just change values.
    llm_provider: str = os.getenv("LLM_PROVIDER", "openai_compatible")
    llm_api_key: str = os.getenv("OPENAI_API_KEY", "")
    llm_base_url: str = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    llm_model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    # Semantic Scholar
    semantic_scholar_api_key: str = os.getenv("SEMANTIC_SCHOLAR_API_KEY", "")

    # Embedding
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

    # Retrieval
    retrieval_alpha: float = float(os.getenv("RETRIEVAL_ALPHA", "0.6"))

    # Server
    host: str = os.getenv("HOST", "0.0.0.0")
    port: int = int(os.getenv("PORT", "8000"))

    # Paths
    data_dir: Path = BASE_DIR / "data"
    papers_dir: Path = data_dir / "papers"
    index_dir: Path = data_dir / "index"

    @property
    def version(self) -> str:
        return "0.1.0"


settings = Settings()


def provider_key_env(provider: str) -> str:
    """Return the env var name for the API key."""
    return "OPENAI_API_KEY"
