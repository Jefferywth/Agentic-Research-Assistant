"""Pydantic models for request/response schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


# ── Paper ──────────────────────────────────────────────────────────────────


class Paper(BaseModel):
    paper_id: str = Field(description="Unique identifier, e.g. arxiv:XXXX.XXXXX")
    title: str
    authors: list[str]
    abstract: str
    published: str
    url: str
    pdf_url: str
    source: str = "arxiv"
    categories: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class PaperChunk(BaseModel):
    chunk_id: str
    paper_id: str
    title: str
    section: str = ""
    text: str
    token_count: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


# ── Search ─────────────────────────────────────────────────────────────────


class SearchRequest(BaseModel):
    query: str
    max_results: int = Field(default=10, ge=1, le=100)


class SearchResponse(BaseModel):
    papers: list[Paper]


# ── Research ───────────────────────────────────────────────────────────────


class ResearchRunRequest(BaseModel):
    topic: str
    max_papers: int = Field(default=10, ge=1, le=50)
    include_pdf: bool = False
    depth: str = Field(default="standard", pattern="^(quick|standard|deep)$")


class AgentTraceStep(BaseModel):
    step_id: str
    agent_name: str
    action: str
    input_summary: str = ""
    output_summary: str = ""
    success: bool = True
    error: str = ""
    latency_seconds: float = 0.0


class ResearchRunResponse(BaseModel):
    topic: str
    report: str
    papers: list[Paper] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    trace: list[AgentTraceStep] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)


# ── QA ──────────────────────────────────────────────────────────────────────


class EvidenceChunk(BaseModel):
    paper_id: str
    chunk_id: str
    text: str
    score: float = 0.0


class AskRequest(BaseModel):
    question: str
    top_k: int = Field(default=5, ge=1, le=20)


class AskResponse(BaseModel):
    answer: str
    evidence: list[EvidenceChunk] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    confidence: float = 0.0
    warnings: list[str] = Field(default_factory=list)


# ── Evaluation ──────────────────────────────────────────────────────────────


class EvalRequest(BaseModel):
    eval_file: str = "data/sample_eval_set.json"
    top_k: int = Field(default=5, ge=1, le=20)


class EvalResponse(BaseModel):
    retrieval_recall_at_k: float = 0.0
    retrieval_precision_at_k: float = 0.0
    citation_accuracy: float = 0.0
    unsupported_claim_rate: float = 0.0
    tool_success_rate: float = 0.0
    latency_seconds: float = 0.0
    notes: str = ""
