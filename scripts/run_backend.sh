#!/usr/bin/env bash
# Start the FastAPI backend
# Usage: bash scripts/run_backend.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

echo "=== Agentic Research Assistant - Backend ==="
echo "Starting FastAPI on http://0.0.0.0:8000"
echo "API docs at http://localhost:8000/docs"
echo ""

uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
