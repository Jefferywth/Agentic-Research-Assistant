"""Tests for text chunking strategies."""

from __future__ import annotations

from backend.retrieval.chunking import chunk_fixed_size, chunk_paragraph, chunk_paper


class TestChunkFixedSize:
    def test_empty_text(self):
        chunks = chunk_fixed_size("", paper_id="test:1", title="Test")
        assert chunks == []

    def test_short_text(self):
        chunks = chunk_fixed_size("Hello world.", paper_id="test:1", title="Test")
        assert len(chunks) == 1
        assert chunks[0].paper_id == "test:1"
        assert chunks[0].text == "Hello world."

    def test_chunk_id_format(self):
        chunks = chunk_fixed_size("Hello world.", paper_id="test:1", title="Test")
        assert chunks[0].chunk_id == "test:1_chunk_0"

    def test_overlap_produces_multiple_chunks(self):
        text = "word " * 200
        chunks = chunk_fixed_size(
            text,
            paper_id="test:1",
            title="Test",
            chunk_size=50,
            chunk_overlap=10,
        )
        assert len(chunks) >= 3

    def test_token_count_set(self):
        text = "Hello world. This is a test paper abstract with enough tokens."
        chunks = chunk_fixed_size(text, paper_id="test:1", title="Test")
        assert chunks[0].token_count > 0


class TestChunkParagraph:
    def test_empty_text(self):
        chunks = chunk_paragraph("", paper_id="test:1", title="Test")
        assert chunks == []

    def test_single_paragraph(self):
        text = "This is a single paragraph."
        chunks = chunk_paragraph(text, paper_id="test:1", title="Test")
        assert len(chunks) == 1
        assert chunks[0].text == "This is a single paragraph."

    def test_multiple_paragraphs(self):
        text = "First paragraph with enough tokens to be its own chunk.\n\nSecond paragraph also long enough to stand alone.\n\nThird paragraph that is also a good length."
        chunks = chunk_paragraph(text, paper_id="test:1", title="Test", max_tokens=12)
        assert len(chunks) >= 2

    def test_section_preserved(self):
        text = "Abstract paragraph content."
        chunks = chunk_paragraph(text, paper_id="test:1", title="Test", section="Abstract")
        assert chunks[0].section == "Abstract"

    def test_large_paragraph_fallback_to_fixed(self):
        """A single oversized paragraph should be sub-chunked."""
        text = "word " * 500
        chunks = chunk_paragraph(
            text,
            paper_id="test:1",
            title="Test",
            max_tokens=100,
            min_tokens=10,
        )
        assert len(chunks) >= 2


class TestChunkPaper:
    def test_fixed_strategy(self):
        chunks = chunk_paper(
            "word " * 200,
            paper_id="test:1",
            title="Test",
            strategy="fixed",
            chunk_size=50,
        )
        assert len(chunks) >= 3

    def test_paragraph_strategy(self):
        chunks = chunk_paper(
            "Para one with enough text to be its own chunk.\n\nPara two also long enough to stand alone.",
            paper_id="test:1",
            title="Test",
            strategy="paragraph",
            chunk_size=12,
        )
        assert len(chunks) >= 2

    def test_unknown_strategy_falls_back(self):
        chunks = chunk_paper(
            "Some text.",
            paper_id="test:1",
            title="Test",
            strategy="invalid",
        )
        assert len(chunks) >= 1
