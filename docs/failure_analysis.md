# Failure Analysis

This document catalogs likely failure modes in the Agentic Research Assistant system, their causes, and mitigation strategies.

## 1. Search Failure

**Symptom**: No papers returned for a valid research topic.

**Causes**:
- arXiv API rate limiting (HTTP 429)
- Network connectivity issues
- Malformed query syntax
- Empty results for specific topic

**Detection**:
- Search agent returns empty paper list
- HTTP errors logged at `backend.tools.arxiv_search`

**Mitigation**:
- Built-in retry with 3 attempts and 3-second delay
- Multiple search queries from planner (covers different phrasings)
- Fallback: use original topic directly as search query
- `--use-cache` flag in `build_index.py` to avoid re-fetching

**Recovery**:
- Add more search queries in planner prompt
- Wait and retry after rate limit cooldown

---

## 2. PDF Parse Failure

**Symptom**: PDF download fails or returns unparseable content.

**Causes**:
- PDF URL is invalid or expired
- arXiv PDF server temporarily unavailable
- PDF exceeds 50MB size limit
- PyMuPDF encounters encrypted or malformed PDF
- Connection timeout (>30s)

**Detection**:
- `parse_pdf_from_url()` returns `{"success": false, "error": "..."}`
- Error logged at `backend.tools.pdf_parser`

**Mitigation**:
- System gracefully falls back to abstract-only mode
- PDF parsing is optional (`include_pdf=False` by default)
- Timeout and size limit enforcement prevents hangs
- Structured error response with success/error fields

**Recovery**: Run without PDF parsing (`include_pdf=false`).

---

## 3. Retrieval Miss

**Symptom**: Retrieval returns low-relevance or empty results for a query.

**Causes**:
- Query uses domain-specific terms absent in indexed chunks
- Embedding model out of vocabulary for technical terms
- BM25 lexical mismatch (synonyms, paraphrases)
- Insufficient chunks indexed
- Chunk granularity too coarse or too fine

**Detection**:
- Retrieval scores near zero
- Empty evidence list in QA response

**Mitigation**:
- Hybrid retrieval (dense + sparse) covers both semantic and lexical gaps
- Configurable α parameter for fusion weighting
- Top-K can be increased (up to 20)
- Reranker interface allows future cross-encoder integration

**Recovery**:
- Index more papers on the topic
- Adjust α toward 0.0 (BM25) or 1.0 (dense) based on query type
- Re-chunk with different parameters

---

## 4. Citation Hallucination

**Symptom**: Generated report cites papers that don't exist or are not in the paper list.

**Causes**:
- LLM invents arXiv IDs that look plausible but are fake
- Writer agent includes citations not in its context
- Prompt does not sufficiently constrain citation generation
- Similarity between real and hallucinated IDs

**Detection**:
- Citation validation in evaluation module
- `CitationEvaluator.evaluate()` checking each cited ID against indexed paper IDs

**Mitigation**:
- Writer prompt explicitly restricts: "Only cite papers present in the provided paper list"
- Citation accuracy metric flags invalid citations
- Verifier agent cross-checks citations before final output
- Regex extraction catches malformed IDs

**Recovery**:
- Post-processing filter to remove invalid citations
- Re-run with stronger prompt constraints

---

## 5. Unsupported Synthesis

**Symptom**: Generated claims are not supported by the retrieved evidence.

**Causes**:
- LLM generates plausible-sounding but unfounded statements
- Abstract-level claims that go beyond available evidence
- Prompt encourages excessive generalization

**Detection**:
- HallucinationEvaluator flags low keyword overlap
- LLM Judge evaluates faithfulness score
- Verifier classifies claims as "unsupported"

**Mitigation**:
- Keyword overlap scoring with stopword filtering
- Sentence-level evaluation granularity
- Configurable threshold for unsupported claims
- Optional LLM-based judge for semantic evaluation

**Recovery**:
- Reduce report verbosity
- Add more evidence chunks to writer context
- Tighten writer prompt constraints

---

## 6. Tool Call Failure

**Symptom**: Agent trace shows failed tool calls.

**Causes**:
- External API unavailability (arXiv, Semantic Scholar)
- Network timeout
- Rate limiting
- Invalid parameters

**Detection**:
- Trace entries with `success: false`
- Error messages in trace
- Tool Success Rate metric below 1.0

**Mitigation**:
- Each tool call has error handling and logging
- Non-fatal errors allow workflow to continue
- Fallback in `search_arxiv`: returns partial results if some queries fail
- Semantic Scholar integration is optional (no-key fallback)

**Recovery**:
- Retry failed operations
- Check API keys and network connectivity

---

## 7. Long Context Truncation

**Symptom**: LLM produces truncated or incomplete outputs for large topics.

**Causes**:
- Too many papers to include in LLM context window
- Chunk text exceeds model's context limit
- Report generation prompt too long with evidence

**Detection**:
- Abrupt end in generated text
- JSON parsing failures in planner/verifier outputs
- Missing sections in final report

**Mitigation**:
- Configurable `max_papers` limits input size
- Chunk text truncated to `text[:300]` in evidence formatting
- Writer receives summarized paper notes, not full text
- Verifier processes one claim at a time

**Recovery**:
- Reduce `max_papers`
- Use `depth="quick"` for shorter processing
- Choose models with larger context windows

---

## Mitigation Summary

| Failure Type | Detection | Prevention | Recovery |
|---|---|---|---|
| Search failure | Logging, empty results | Retry, multi-query | Cache, manual queries |
| PDF parse failure | Error response | Optional flag, fallback | Abstract-only mode |
| Retrieval miss | Low scores | Hybrid retrieval | Index more, tune α |
| Citation hallucination | Validation metric | Constrained prompt | Post-filter |
| Unsupported synthesis | Hallucination eval | Evidence grounding | Tighten constraints |
| Tool call failure | Trace, metrics | Error handling, fallbacks | Retry |
| Context truncation | Truncated output | Limit inputs, summary | Reduce scope |
