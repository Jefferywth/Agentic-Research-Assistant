#!/usr/bin/env bash
# Run the evaluation suite
# Usage: bash scripts/run_eval.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

echo "=== Agentic Research Assistant - Evaluation ==="
echo ""

# Check if papers are indexed
if [ ! -f "data/papers/papers.jsonl" ]; then
    echo "Warning: No indexed papers found. Run build_index.py first."
    echo "  python scripts/build_index.py --query \"LLM agents\" --max-papers 10"
    echo ""
fi

python -m backend.evaluation.run_eval --eval-file data/sample_eval_set.json --top-k 5 "$@"
