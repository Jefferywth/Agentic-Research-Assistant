"""Short-term memory for in-memory conversation state."""

from __future__ import annotations

from typing import Any


class ShortTermMemory:
    """In-memory buffer for recent context.

    For MVP this is a simple list-based buffer.
    Future: sliding window, summarization-based compression.
    """

    def __init__(self, max_items: int = 50):
        self._items: list[dict[str, Any]] = []
        self._max_items = max_items

    def add(self, item: dict[str, Any]) -> None:
        self._items.append(item)
        if len(self._items) > self._max_items:
            self._items.pop(0)

    def get_all(self) -> list[dict[str, Any]]:
        return list(self._items)

    def clear(self) -> None:
        self._items.clear()
