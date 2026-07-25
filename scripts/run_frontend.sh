#!/usr/bin/env bash
# Start the Streamlit frontend
# Usage: bash scripts/run_frontend.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

echo "=== Agentic Research Assistant - Frontend ==="
echo "Make sure the backend is running (make backend)"
echo "Starting Streamlit on http://localhost:8501"
echo ""

streamlit run frontend/streamlit_app.py
