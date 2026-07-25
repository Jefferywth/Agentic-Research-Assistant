# System Design

## Problem Definition

Researchers need to keep up with rapidly growing scientific literature. Traditional manual literature review is time-consuming and error-prone. **Agentic Research Assistant** automates this process by combining:

- **Agentic workflow**: Planning, searching, reading, verifying, and writing
- **Retrieval-Augmented Generation (RAG)**: Evidence-grounded answer generation
- **Evaluation metrics**: Measuring retrieval, citation, and hallucination quality

## System Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    User Interface                        │
│  ┌──────────────────────────────────────────────────┐   │
│  │              Streamlit Frontend                    │   │
│  │  [Research Report]  [Paper QA]  [Evaluation]      │   │
│  └───────────────────────┬──────────────────────────┘   │
├──────────────────────────┼──────────────────────────────┤
│                    FastAPI Backend                       │
│  ┌───────────────────────┼──────────────────────────┐   │
│  │  /health  /papers/*  /research/*  /eval/*        │   │
│  └───────────────────────┼──────────────────────────┘   │
│                          │                              │
│  ┌───────────────────────┼──────────────────────────┐   │
│  │              LangGraph Workflow                   │   │
│  │  Planner → Search → Reader → Writer → Verifier   │   │
│  └───────────────────────┼──────────────────────────┘   │
│                          │                              │
│  ┌───────────────────────┼──────────────────────────┐   │
│  │              Retrieval Pipeline                   │   │
│  │  Embeddings → FAISS (Dense) + BM25 (Sparse)     │   │
│  │         → Score Fusion → Reranker                │   │
│  └───────────────────────┼──────────────────────────┘   │
├──────────────────────────┼──────────────────────────────┤
│                    Data Layer                            │
│  ┌──────────────────────────────────────────────────┐   │
│  │  Paper Store (JSONL)   │   Index (FAISS/Pickle)  │   │
│  └──────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────┘
```

## Agent Workflow

The core research workflow is a **LangGraph StateGraph** with five nodes:

### 1. Planner Agent
- **Input**: User research topic
- **Process**: Uses LLM to generate search queries, subquestions, and selection criteria
- **Output**: Structured JSON with multiple search queries
- **Fallback**: If LLM fails, uses topic directly as query

### 2. Search Agent
- **Input**: Search queries from planner
- **Tool**: arXiv API (via `arxiv` Python package)
- **Process**: Searches across all queries, deduplicates results
- **Output**: List of candidate papers with metadata
- **Retry**: 3 retries with 3-second delay on rate limiting

### 3. Reader Agent
- **Input**: Selected papers
- **Process**: 
  - Chunks abstract text using paragraph-aware chunking
  - Optionally downloads and parses PDFs via PyMuPDF
  - Stores chunks in PaperStore and FAISS/BM25 indexes
- **Output**: Paper chunks with metadata

### 4. Writer Agent
- **Input**: Topic and papers
- **Process**: Uses LLM to generate structured literature review
- **Output**: Report with sections: Executive Summary, Key Papers, Research Directions, Methods, Datasets, Limitations, Future Work, References
- **Constraint**: Only cites papers from the retrieved paper list

### 5. Verifier Agent
- **Input**: Draft report and evidence chunks
- **Process**: Classifies each sentence as supported/partially_supported/unsupported
- **Output**: Verification annotations per claim
- **Non-fatal**: Errors in verification do not block report delivery

## Retrieval Design

### Hybrid Retrieval Pipeline

```
Query → [Dense (FAISS)] → scores → Min-Max Normalize
      → [BM25]          → scores → Min-Max Normalize
      → Weighted Fusion (α=0.6 dense + 0.4 BM25)
      → [Reranker]      → final ranking
```

- **Dense**: `sentence-transformers/all-MiniLM-L6-v2` → FAISS IndexFlatIP (cosine similarity)
- **Sparse**: BM25Okapi (rank-bm25)
- **Fusion**: `hybrid_score = α * norm_dense + (1-α) * norm_bm25` where default α=0.6
- **Reranker**: Identity (MVP) with pluggable interface for model-based reranking

### Chunking Strategies

- **Fixed-size**: 512 tokens with 64-token overlap via tiktoken
- **Paragraph-aware**: Splits on double newlines, merges until max_tokens, sub-chunks oversized paragraphs
- **Metadata**: Each chunk preserves paper_id, title, section, text, token_count

## Citation Verification Design

1. **Extraction**: Regex-based citation extraction (`arxiv:XXXX.XXXXX`)
2. **Validation**: Check cited IDs against known indexed papers
3. **Claim Support**: 
   - Keyword overlap scoring (with stopword filtering)
   - Optional LLM judge for semantic evaluation
   - Threshold-based classification

## Limitations

- **arXiv-only search**: Currently limited to arXiv; Semantic Scholar integration is optional
- **Abstract-only mode**: Without PDF parsing, only abstracts are analyzed
- **Simple reranker**: MVP uses identity reranker, no cross-encoder
- **No persistent database**: Uses JSONL files and pickled indexes
- **Single-language**: English papers only
- **No streaming**: Research workflow is synchronous; large topics take time
- **Approximate hallucination detection**: Keyword overlap is a proxy, not semantic understanding (unless LLM judge is configured)
