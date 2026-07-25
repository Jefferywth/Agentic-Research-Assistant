# Roadmap

## Completed ✅

### Phase 1: Project Skeleton
- [x] Repository structure
- [x] Configuration loading
- [x] FastAPI app with health endpoint
- [x] Pydantic schemas
- [x] Logging setup

### Phase 2: Paper Search and Store
- [x] arXiv API integration
- [x] Paper metadata normalization
- [x] JSONL-based paper store
- [x] `/papers/search` endpoint

### Phase 3: Retrieval Pipeline
- [x] Fixed-size and paragraph-aware chunking
- [x] Sentence-transformer embeddings
- [x] FAISS dense index
- [x] BM25 sparse index
- [x] Hybrid retrieval with score fusion
- [x] Pluggable reranker interface

### Phase 4: LLM Client and Prompts
- [x] OpenAI-compatible LLM abstraction
- [x] JSON extraction utilities
- [x] Prompt templates (planner, analysis, writer, verifier, QA)

### Phase 5: Agent Workflow
- [x] LangGraph StateGraph with 5 nodes
- [x] Planner → Search → Reader → Writer → Verifier
- [x] Agent trace recording
- [x] Error handling and fallbacks

### Phase 6: Question Answering
- [x] `/research/ask` endpoint
- [x] Evidence retrieval and formatting
- [x] Confidence scoring and warnings

### Phase 7: Evaluation
- [x] Metrics module (Recall@K, Precision@K, Citation Accuracy, etc.)
- [x] Citation extraction and validation
- [x] Hallucination evaluation (keyword overlap)
- [x] LLM-based judge
- [x] CLI and API evaluation endpoints
- [x] Sample evaluation dataset

### Phase 8: Frontend
- [x] Streamlit UI with 3 tabs
- [x] Research report generation interface
- [x] Paper QA interface
- [x] Evaluation interface

### Phase 9: Documentation and Polish
- [x] README with quick start and examples
- [x] System design document
- [x] Evaluation report
- [x] Failure analysis
- [x] Model provider configuration guide
- [x] Docker support
- [x] Makefile and scripts

## Short-term Improvements

### Better PDF Processing
- [ ] Intelligent section extraction from PDFs
- [ ] Figure and table extraction
- [ ] Reference parsing from PDF bibliographies

### Enhanced Retrieval
- [ ] Cross-encoder reranker (e.g., BAAI/bge-reranker-v2-m3)
- [ ] Query expansion with LLM-generated synonyms
- [ ] Hybrid search with configurable per-query α weighting
- [ ] Approximate Nearest Neighbor index (IVF, HNSW) for larger corpora

### Evaluation
- [ ] Semantic hallucination detection via NLI models
- [ ] Human evaluation annotation tool
- [ ] Automated benchmark integration (e.g., KILT, FEVER)
- [ ] Citation precision and recall at sentence level

## Medium-term Goals

### Multi-Source Search
- [ ] Semantic Scholar integration with full API support
- [ ] PubMed/PubMedCentral search
- [ ] DBLP and OpenAlex integration
- [ ] Cross-source paper deduplication

### Advanced Agent Features
- [ ] Conditional branching in workflow (skip reader if not needed)
- [ ] Parallel paper processing
- [ ] Iterative refinement loop (writer → verifier → revise)
- [ ] Human-in-the-loop verification step
- [ ] Session persistence and history

### Infrastructure
- [ ] SQLite/PostgreSQL database for paper storage
- [ ] Async API endpoints with background task management
- [ ] WebSocket streaming for real-time progress updates
- [ ] Caching layer for LLM responses (reduce API costs)
- [ ] GitHub Actions CI/CD

## Long-term Vision

### Scale
- [ ] Support for 10K+ paper collections
- [ ] Cluster-based indexing with distributed FAISS
- [ ] Incremental indexing for continuous paper ingestion

### Quality
- [ ] Multi-LLM judge ensemble for evaluation
- [ ] Automated calibration of hallucination thresholds
- [ ] Citation graph traversal for literature discovery
- [ ] Research trend analysis and timeline generation

### Features
- [ ] Multi-language paper support
- [ ] Interactive literature map visualization
- [ ] Collaborative annotations and sharing
- [ ] API for external tool integration
- [ ] Custom report templates and formats
