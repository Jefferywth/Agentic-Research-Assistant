# Agentic Research Assistant

<div align="center">

An **agentic LLM system** for scientific literature review — search papers, retrieve evidence, generate citation-aware reports, and evaluate reliability.

[![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green?logo=fastapi)](https://fastapi.tiangolo.com)
[![LangGraph](https://img.shields.io/badge/LangGraph-0.2-purple)](https://langchain-ai.github.io/langgraph/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.41-red?logo=streamlit)](https://streamlit.io)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)

</div>

---

## Architecture Overview

```
User Input → Planner → Search (arXiv) → Reader → Writer → Verifier → Report
                              ↓
                         Hybrid RAG
                    ┌──────┴──────┐
                 Dense (FAISS)   Sparse (BM25)
                    └──────┬──────┘
                       Score Fusion
                           ↓
                    Evidence + Citations
```

## Features

- **🤖 Agentic Workflow**: LangGraph-based pipeline with planner, search, reader, writer, and verifier agents
- **📚 Paper Search**: arXiv API integration with metadata normalization
- **🔍 Hybrid Retrieval**: Dense (FAISS + sentence-transformers) + Sparse (BM25) with score fusion
- **📄 PDF Parsing**: Optional full-text extraction via PyMuPDF (falls back to abstract-only)
- **📝 Structured Reports**: Automatically generated literature reviews with sections, citations, and evidence
- **💬 Grounded QA**: Evidence-based question answering with confidence scores
- **📊 Evaluation Suite**: Retrieval Recall/Precision@K, Citation Accuracy, Unsupported Claim Rate, Tool Success Rate
- **🔌 Multi-Provider LLM**: OpenAI, DeepSeek, Qwen, or any OpenAI-compatible API
- **🌐 Web UI & API**: Streamlit frontend + FastAPI backend with full REST API

## Quick Start

### Prerequisites

- Python 3.11+
- pip

### Setup

```bash
# Clone and enter the project
git clone <repo-url>
cd agentic-research-assistant

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env — at minimum set OPENAI_API_KEY
```

### Run

```bash
# Start the backend (terminal 1)
make backend

# Start the frontend (terminal 2)
make frontend

# Or use scripts
bash scripts/run_backend.sh
bash scripts/run_frontend.sh
```

### Verify

```bash
# Health check
curl http://localhost:8000/health

# Search papers
curl -X POST http://localhost:8000/papers/search \
  -H "Content-Type: application/json" \
  -d '{"query":"LLM agents","max_results":5}'
```

### Run Tests

```bash
pytest
```

## Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `OPENAI_API_KEY` | Yes* | — | LLM API key |
| `OPENAI_BASE_URL` | No | `https://api.openai.com/v1` | API endpoint |
| `OPENAI_MODEL` | No | `gpt-4o-mini` | Model name |
| `LLM_PROVIDER` | No | `openai_compatible` | Provider type |
| `EMBEDDING_MODEL` | No | `sentence-transformers/all-MiniLM-L6-v2` | Embedding model |
| `RETRIEVAL_ALPHA` | No | `0.6` | Dense weight in hybrid search |

*\* Required for research/QA features. Tests use mocks.*

See [docs/model_provider.md](docs/model_provider.md) for DeepSeek, Qwen, and local model setup.

## API Endpoints

### `GET /health`
Health check. Returns `{"status": "ok", "version": "0.1.0"}`.

### `POST /papers/search`
Search arXiv for papers.

```json
{"query": "LLM agents", "max_results": 10}
```

### `POST /research/run`
Run the full agentic research workflow.

```json
{
  "topic": "Recent progress on LLM-based autonomous agents",
  "max_papers": 10,
  "include_pdf": false,
  "depth": "standard"
}
```

Returns a structured report with citations, papers, trace, and metrics.

### `POST /research/ask`
Ask a grounded question about indexed papers.

```json
{"question": "What are the main limitations of LLM agents?", "top_k": 5}
```

### `POST /eval/run`
Run evaluation metrics.

```json
{"eval_file": "data/sample_eval_set.json", "top_k": 5}
```

## Screenshots

> *Screenshots placeholder — run the app to see the UI.*

| Tab | Description |
|-----|-------------|
| 🔬 Research Report | Enter topic, run agent workflow, view generated report |
| 💬 Paper QA | Ask questions, view evidence and confidence scores |
| 📊 Evaluation | Run metrics, view results table, download JSON |

## Evaluation

```bash
# Via Makefile
make eval

# Via CLI
python -m backend.evaluation.run_eval --eval-file data/sample_eval_set.json --top-k 5

# Via API
curl -X POST http://localhost:8000/eval/run \
  -H "Content-Type: application/json" \
  -d '{"eval_file": "data/sample_eval_set.json", "top_k": 5}'
```

### Metrics

| Metric | Description |
|--------|-------------|
| Retrieval Recall@K | Fraction of relevant docs retrieved in top-K |
| Retrieval Precision@K | Fraction of top-K results that are relevant |
| Citation Accuracy | Fraction of citations that reference real indexed papers |
| Unsupported Claim Rate | Fraction of claims unsupported by evidence |
| Tool Success Rate | Fraction of successful external tool calls |

## Project Structure

```
agentic-research-assistant/
├── backend/
│   ├── main.py                 # FastAPI entry point
│   ├── config.py               # Environment config
│   ├── schemas.py              # Pydantic models
│   ├── api/                    # REST endpoints
│   ├── agents/                 # LangGraph workflow
│   │   ├── graph.py            # StateGraph orchestration
│   │   ├── planner.py          # Search query generation
│   │   ├── search_agent.py     # Paper search
│   │   ├── reader_agent.py     # PDF/abstract parsing
│   │   ├── writer_agent.py     # Report generation
│   │   └── verifier_agent.py   # Claim verification
│   ├── tools/                  # External integrations
│   │   ├── arxiv_search.py     # arXiv API
│   │   ├── paper_store.py      # JSONL storage
│   │   └── pdf_parser.py       # PyMuPDF parsing
│   ├── retrieval/              # RAG pipeline
│   │   ├── chunking.py         # Text chunking
│   │   ├── embeddings.py       # Sentence transformers
│   │   ├── dense_index.py      # FAISS index
│   │   ├── bm25_index.py       # BM25 index
│   │   └── hybrid_retriever.py # Score fusion
│   ├── llm/                    # LLM abstraction
│   │   ├── base.py             # BaseLLMClient
│   │   ├── openai_compatible.py
│   │   └── prompts.py          # Prompt templates
│   └── evaluation/             # Evaluation suite
│       ├── metrics.py
│       ├── citation_eval.py
│       ├── hallucination_eval.py
│       ├── judge.py
│       └── run_eval.py
├── frontend/
│   ├── streamlit_app.py        # Main UI
│   └── components.py           # UI components
├── tests/                      # pytest suite (120+ tests)
├── docs/                       # Documentation
├── data/                       # Papers, indexes, eval sets
└── scripts/                    # CLI utilities
└── Dockerfile / docker-compose.yml
```

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Backend | Python 3.11+, FastAPI, Pydantic v2 |
| Agent Workflow | LangGraph StateGraph |
| LLM Abstraction | OpenAI-compatible client (multi-provider) |
| Dense Retrieval | sentence-transformers + FAISS |
| Sparse Retrieval | rank-bm25 (BM25Okapi) |
| Score Fusion | Min-max normalized weighted sum |
| Text Chunking | tiktoken (fixed + paragraph-aware) |
| Paper Search | arXiv Python API |
| PDF Parsing | PyMuPDF (optional, abstract-only fallback) |
| Frontend | Streamlit (3-tab UI) |
| Testing | pytest (120+ tests, mocked LLM/network) |
| Evaluation | Custom metrics (Recall@K, Precision@K, citation accuracy, hallucination rate) |

## Roadmap

- **Short-term**: Cross-encoder reranker, multi-source search (Semantic Scholar, PubMed), query expansion
- **Medium-term**: Conditional agent branching, persistent database, async endpoints with streaming, CI/CD
- **Long-term**: 10K+ paper collections, multi-LLM judge ensemble, citation graph traversal, multi-language support

Full roadmap: [docs/roadmap.md](docs/roadmap.md)

## Resume Highlights

This project demonstrates:

- **Agent System Design**: Built a LangGraph-based multi-agent workflow with planner, search, reader, writer, and verifier agents, recording full execution traces for debugging and evaluation.
- **RAG Pipeline**: Implemented hybrid retrieval with dense (FAISS + sentence-transformers) and sparse (BM25) search, score fusion, and pluggable reranking for evidence-grounded generation.
- **LLM Abstraction**: Designed a provider-agnostic LLM client interface supporting OpenAI, DeepSeek, Qwen, and local models through OpenAI-compatible endpoints.
- **Evaluation Framework**: Developed comprehensive evaluation metrics including Retrieval Recall/Precision@K, Citation Accuracy, Unsupported Claim Rate, and Tool Success Rate with both CLI and API interfaces.
- **Engineering Quality**: 120+ tests, typed schemas, modular architecture, comprehensive error handling, Docker support, and thorough documentation.

## Documentation

- [System Design](docs/system_design.md) — Architecture, workflow, retrieval design
- [Evaluation Report](docs/evaluation_report.md) — Metrics, how to run, interpretation
- [Failure Analysis](docs/failure_analysis.md) — Failure modes and mitigations
- [Model Provider Guide](docs/model_provider.md) — Multi-provider LLM setup
- [Roadmap](docs/roadmap.md) — Current and planned features

## License

MIT

---

<div align="center">

Built with FastAPI, LangGraph, Streamlit, and ❤️

</div>
