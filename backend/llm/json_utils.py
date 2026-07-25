"""JSON extraction utilities for LLM responses."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

logger = logging.getLogger(__name__)


def extract_json(text: str) -> dict[str, Any] | list[Any] | None:
    """Extract a JSON object or array from LLM response text.

    Handles:
    - Pure JSON responses.
    - JSON embedded in markdown code blocks (```json ... ```).
    - JSON preceded or followed by explanatory text.
    - Truncated JSON (best-effort).

    Args:
        text: Raw LLM response text.

    Returns:
        Parsed JSON data, or None if extraction fails.
    """
    if not text or not text.strip():
        return None

    text = text.strip()

    # Strategy 1: Try to parse the whole text as JSON
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Strategy 2: Find JSON in markdown code blocks
    json_patterns = [
        r"```(?:json)?\s*\n?(.*?)\n?```",  # ```json ... ```
        r"```(?:json)?\s*(.*?)\s*```",      # ```json ... ``` (single line)
    ]
    for pattern in json_patterns:
        match = re.search(pattern, text, re.DOTALL)
        if match:
            candidate = match.group(1).strip()
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                # Might be truncated; try best-effort
                parsed = _try_fix_truncated_json(candidate)
                if parsed is not None:
                    return parsed

    # Strategy 3: Find anything that looks like a JSON object or array
    for delimiter_start, delimiter_end in [("{", "}"), ("[", "]")]:
        start_idx = text.find(delimiter_start)
        if start_idx == -1:
            continue
        # Find the matching closing delimiter
        depth = 1
        end_idx = start_idx + 1
        while end_idx < len(text) and depth > 0:
            if text[end_idx] == delimiter_start:
                depth += 1
            elif text[end_idx] == delimiter_end:
                depth -= 1
            end_idx += 1
        if depth == 0:
            candidate = text[start_idx:end_idx]
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                pass

    # Strategy 4: Try to fix truncated JSON
    parsed = _try_fix_truncated_json(text)
    if parsed is not None:
        return parsed

    return None


def _try_fix_truncated_json(text: str) -> dict[str, Any] | list[Any] | None:
    """Attempt to fix and parse truncated JSON."""
    for _ in range(10):
        try:
            return json.loads(text)
        except json.JSONDecodeError as e:
            err_msg = str(e)
            # Handle truncated strings
            if "Unterminated string" in err_msg:
                text += '"'
                continue
            # Handle missing closing braces/brackets
            if ("unexpected EOF" in err_msg
                    or "Expecting" in err_msg
                    or "unexpected character" in err_msg):
                if text.count("{") > text.count("}"):
                    text += "}"
                elif text.count("[") > text.count("]"):
                    text += "]"
                else:
                    break
            else:
                break
    return None


def extract_json_array(text: str) -> list[Any] | None:
    """Extract a JSON array from LLM response text."""
    result = extract_json(text)
    if isinstance(result, list):
        return result
    return None


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract a JSON object from LLM response text."""
    result = extract_json(text)
    if isinstance(result, dict):
        return result
    return None
