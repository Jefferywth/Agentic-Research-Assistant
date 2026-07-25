"""Local paper store using JSONL files."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from threading import Lock
from typing import Any

from backend.config import settings
from backend.schemas import Paper, PaperChunk

logger = logging.getLogger(__name__)


class PaperStore:
    """Simple JSONL-based paper and chunk storage.

    Stores papers in data/papers/papers.jsonl
    and chunks in data/papers/chunks.jsonl
    """

    def __init__(self, papers_dir: Path | None = None):
        self.papers_dir = papers_dir or settings.papers_dir
        self.papers_dir.mkdir(parents=True, exist_ok=True)
        self._papers_file = self.papers_dir / "papers.jsonl"
        self._chunks_file = self.papers_dir / "chunks.jsonl"
        self._lock = Lock()
        self._papers: dict[str, Paper] = {}
        self._chunks: dict[str, PaperChunk] = {}
        self._loaded = False

    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True

        if self._papers_file.exists():
            with open(self._papers_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            data = json.loads(line)
                            paper = Paper(**data)
                            self._papers[paper.paper_id] = paper
                        except Exception as e:
                            logger.warning("Failed to load paper from JSONL: %s", e)

        if self._chunks_file.exists():
            with open(self._chunks_file, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        try:
                            data = json.loads(line)
                            chunk = PaperChunk(**data)
                            self._chunks[chunk.chunk_id] = chunk
                        except Exception as e:
                            logger.warning("Failed to load chunk from JSONL: %s", e)

        logger.info(
            "Loaded %d papers and %d chunks from disk",
            len(self._papers),
            len(self._chunks),
        )

    def _save_papers(self) -> None:
        with self._lock:
            with open(self._papers_file, "w", encoding="utf-8") as f:
                for paper in self._papers.values():
                    f.write(paper.model_dump_json() + "\n")

    def _save_chunks(self) -> None:
        with self._lock:
            with open(self._chunks_file, "w", encoding="utf-8") as f:
                for chunk in self._chunks.values():
                    f.write(chunk.model_dump_json() + "\n")

    def add_paper(self, paper: Paper) -> None:
        self._load()
        self._papers[paper.paper_id] = paper
        self._save_papers()
        logger.debug("Stored paper: %s", paper.paper_id)

    def add_papers(self, papers: list[Paper]) -> int:
        self._load()
        count = 0
        for paper in papers:
            if paper.paper_id not in self._papers:
                self._papers[paper.paper_id] = paper
                count += 1
        if count > 0:
            self._save_papers()
        logger.info("Added %d new papers (total: %d)", count, len(self._papers))
        return count

    def get_paper(self, paper_id: str) -> Paper | None:
        self._load()
        return self._papers.get(paper_id)

    def list_papers(self) -> list[Paper]:
        self._load()
        return list(self._papers.values())

    def add_chunk(self, chunk: PaperChunk) -> None:
        self._load()
        self._chunks[chunk.chunk_id] = chunk
        self._save_chunks()

    def add_chunks(self, chunks: list[PaperChunk]) -> int:
        self._load()
        count = 0
        for chunk in chunks:
            if chunk.chunk_id not in self._chunks:
                self._chunks[chunk.chunk_id] = chunk
                count += 1
        if count > 0:
            self._save_chunks()
        return count

    def get_chunks_for_paper(self, paper_id: str) -> list[PaperChunk]:
        self._load()
        return [c for c in self._chunks.values() if c.paper_id == paper_id]

    def get_all_chunks(self) -> list[PaperChunk]:
        self._load()
        return list(self._chunks.values())

    def clear(self) -> None:
        self._papers.clear()
        self._chunks.clear()
        self._save_papers()
        self._save_chunks()
        logger.info("Cleared all papers and chunks")

    @property
    def paper_count(self) -> int:
        self._load()
        return len(self._papers)

    @property
    def chunk_count(self) -> int:
        self._load()
        return len(self._chunks)
