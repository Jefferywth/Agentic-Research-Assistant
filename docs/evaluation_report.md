# Evaluation Report

## Metrics Definitions

### 1. Retrieval Recall@K

$$ \text{Recall@K} = \frac{|\text{relevant retrieved documents at K}|}{|\text{total relevant documents}|} $$

Measures the fraction of relevant documents successfully retrieved in the top-K results.

### 2. Retrieval Precision@K

$$ \text{Precision@K} = \frac{|\text{relevant retrieved documents at K}|}{K} $$

Measures the fraction of top-K results that are relevant.

### 3. Citation Accuracy

$$ \text{Citation Accuracy} = \frac{|\text{valid citations}|}{|\text{total citations}|} $$

A citation is valid if:
- It refers to a paper in the indexed paper list
- The cited paper appears in retrieved evidence for the answer/report

### 4. Unsupported Claim Rate

$$ \text{Unsupported Claim Rate} = \frac{|\text{unsupported sentences}|}{|\text{total sentences}|} $$

Approximated by:
- Splitting generated text into sentences
- Computing keyword overlap with evidence (stopword-filtered)
- Marking sentences below threshold as unsupported
- Optional: LLM-based semantic judge for more accurate evaluation

### 5. Tool Success Rate

$$ \text{Tool Success Rate} = \frac{\text{successful tool calls}}{\text{total tool calls}} $$

Tracks reliability of external tool use (arXiv searches, PDF downloads, etc.).

### 6. Latency

End-to-end runtime in seconds for the full evaluation pipeline.

## How to Run Evaluation

### Via API

```bash
curl -X POST http://localhost:8000/eval/run \
  -H "Content-Type: application/json" \
  -d '{"eval_file": "data/sample_eval_set.json", "top_k": 5}'
```

Response:
```json
{
  "retrieval_recall_at_k": 0.0,
  "retrieval_precision_at_k": 0.0,
  "citation_accuracy": 0.0,
  "unsupported_claim_rate": 0.0,
  "tool_success_rate": 0.0,
  "latency_seconds": 0.0,
  "notes": "..."
}
```

### Via CLI

```bash
python -m backend.evaluation.run_eval --eval-file data/sample_eval_set.json --top-k 5
```

### Via Script

```bash
bash scripts/run_eval.sh
```

## Sample Eval Set

Located at `data/sample_eval_set.json`:

```json
[
  {
    "query": "What are common limitations of LLM agents?",
    "relevant_paper_ids": ["arxiv:1234.56789"],
    "expected_keywords": ["planning", "tool use", "memory"],
    "answerable": true
  }
]
```

## Sample Results Placeholder

After indexing real papers and running evaluation, results will appear here:

| Metric | Value | Notes |
|--------|-------|-------|
| Recall@5 | - | Depends on indexed papers |
| Precision@5 | - | Depends on indexed papers |
| Citation Accuracy | - | Depends on report quality |
| Unsupported Claim Rate | - | Depends on evidence quality |
| Tool Success Rate | - | Depends on API availability |
| Latency | - | Depends on index size |

## How to Interpret Metrics

| Metric | Good | Fair | Poor |
|--------|------|------|------|
| Recall@K | > 0.7 | 0.4 - 0.7 | < 0.4 |
| Precision@K | > 0.6 | 0.3 - 0.6 | < 0.3 |
| Citation Accuracy | > 0.9 | 0.7 - 0.9 | < 0.7 |
| Unsupported Claim Rate | < 0.1 | 0.1 - 0.3 | > 0.3 |
| Tool Success Rate | > 0.95 | 0.8 - 0.95 | < 0.8 |

## Ablation Ideas

1. **Alpha ablation**: Vary fusion weight α from 0.0 (pure BM25) to 1.0 (pure dense)
2. **Chunk size ablation**: Compare 256 vs 512 vs 1024 token chunks
3. **Threshold ablation**: Evaluate different hallucination thresholds (0.05, 0.1, 0.15, 0.2)
4. **LLM judge vs keyword**: Compare LLM-based vs keyword-based hallucination detection
5. **With/without PDF**: Compare abstract-only vs full-text chunking
