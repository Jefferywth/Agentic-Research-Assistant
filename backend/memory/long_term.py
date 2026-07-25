"""Long-term memory for persistent cross-session knowledge.

Placeholder for future implementation.
Planned features:
- JSONL-based persistent storage
- Summarization of past research sessions
- Cross-session knowledge accumulation

Currently provides a no-op interface.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class LongTermMemory:
    """Persistent memory across research sessions.

    Future: store session summaries, user preferences, paper interaction history.
    """

    def __init__(self, storage_path: str = "data/memory.jsonl"):
        self._path = Path(storage_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def save_session(self, session_data: dict[str, Any]) -> None:
        """Save a session summary for future reference."""
        try:
            with open(self._path, "a") as f:
                f.write(json.dumps(session_data) + "\n")
        except OSError as e:
            logger.warning("Failed to save session memory: %s", e)

    def get_recent_sessions(self, n: int = 5) -> list[dict[str, Any]]:
        """Retrieve recent session summaries."""
        if not self._path.exists():
            return []
        try:
            sessions = []
            with open(self._path) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        sessions.append(json.loads(line))
            return sessions[-n:]
        except (OSError, json.JSONDecodeError) as e:
            logger.warning("Failed to load session memory: %s", e)
            return []

    def clear(self) -> None:
        """Wipe all stored memory."""
        try:
            self._path.unlink(missing_ok=True)
        except OSError as e:
            logger.warning("Failed to clear session memory: %s", e)
