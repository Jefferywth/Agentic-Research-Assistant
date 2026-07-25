"""Tests for JSON extraction from LLM responses."""

from __future__ import annotations

from backend.llm.json_utils import extract_json, extract_json_object, extract_json_array


class TestExtractJson:
    def test_pure_json_object(self):
        text = '{"key": "value", "num": 42}'
        result = extract_json(text)
        assert result == {"key": "value", "num": 42}

    def test_pure_json_array(self):
        text = '[{"a": 1}, {"b": 2}]'
        result = extract_json(text)
        assert isinstance(result, list)
        assert len(result) == 2

    def test_json_in_code_block(self):
        text = 'Here is the result:\n```json\n{"answer": 42}\n```\nHope that helps.'
        result = extract_json(text)
        assert result == {"answer": 42}

    def test_json_in_code_block_no_lang(self):
        text = '```\n{"hello": "world"}\n```'
        result = extract_json(text)
        assert result == {"hello": "world"}

    def test_json_with_explanatory_text(self):
        text = 'Based on the analysis, the result is: {"score": 0.95, "label": "positive"} Please review.'
        result = extract_json(text)
        assert result == {"score": 0.95, "label": "positive"}

    def test_empty_text(self):
        assert extract_json("") is None
        assert extract_json("   ") is None

    def test_no_json_found(self):
        assert extract_json("This is just plain text without any JSON.") is None

    def test_truncated_json_adds_braces(self):
        text = '{"key": "value"'
        result = extract_json(text)
        assert result is not None

    def test_nested_json(self):
        text = '{"level1": {"level2": {"level3": [1, 2, 3]}}}'
        result = extract_json(text)
        assert result["level1"]["level2"]["level3"] == [1, 2, 3]

    def test_json_with_escaped_chars(self):
        text = '{"text": "line1\\nline2\\ttab"}'
        result = extract_json(text)
        assert "line1" in result["text"]


class TestExtractJsonObject:
    def test_extracts_object(self):
        result = extract_json_object('{"a": 1}')
        assert result == {"a": 1}

    def test_returns_none_for_array(self):
        result = extract_json_object("[1, 2, 3]")
        assert result is None


class TestExtractJsonArray:
    def test_extracts_array(self):
        result = extract_json_array("[1, 2, 3]")
        assert result == [1, 2, 3]

    def test_returns_none_for_object(self):
        result = extract_json_array('{"a": 1}')
        assert result is None
