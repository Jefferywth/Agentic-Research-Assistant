#!/usr/bin/env python
"""Run a research task from the CLI.

Usage:
    python scripts/run_research_task.py --topic "LLM agents" --max-papers 5
    python scripts/run_research_task.py --topic "RAG" --include-pdf --depth deep
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.agents.graph import ResearchWorkflow
from backend.config import provider_key_env, settings
from backend.llm import get_llm_client
from backend.logging_config import setup_logging

setup_logging()


def main():
    parser = argparse.ArgumentParser(description="Run a research task from CLI")
    parser.add_argument("--topic", type=str, required=True, help="Research topic")
    parser.add_argument("--max-papers", type=int, default=10, help="Max papers to retrieve")
    parser.add_argument("--include-pdf", action="store_true", help="Parse PDFs (slower)")
    parser.add_argument("--depth", type=str, default="standard", choices=["quick", "standard", "deep"])
    parser.add_argument("--output", type=str, default="", help="Output file for report (optional)")
    args = parser.parse_args()

    print("=" * 60)
    print(f"Research Task: {args.topic}")
    print("=" * 60)

    if not settings.llm_api_key:
        print(f"Error: {provider_key_env(settings.llm_provider)} not set in .env")
        sys.exit(1)

    try:
        llm = get_llm_client()
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)

    workflow = ResearchWorkflow(llm)

    print(f"\nDepth: {args.depth}")
    print(f"Max papers: {args.max_papers}")
    print(f"Include PDF: {args.include_pdf}")
    print("\nRunning workflow...\n")

    start = time.time()

    result = workflow.run(
        topic=args.topic,
        depth=args.depth,
        max_papers=args.max_papers,
        include_pdf=args.include_pdf,
    )

    elapsed = time.time() - start

    print(f"\n{'=' * 60}")
    print(f"Completed in {elapsed:.1f}s")

    if result.get("errors"):
        print(f"\nWarnings ({len(result['errors'])}):")
        for err in result["errors"][:5]:
            print(f"  ⚠ {err}")

    print("\n--- Report ---")
    report = result.get("final_report", result.get("draft_report", "No report generated."))
    print(report[:2000])

    if len(report) > 2000:
        print(f"\n... (truncated, {len(report)} total chars)")

    citations = result.get("citations", [])
    if citations:
        print(f"\nCitations ({len(citations)}):")
        for c in citations:
            print(f"  • {c}")

    trace = result.get("trace", [])
    print(f"\nTrace steps: {len(trace)}")
    for step in trace:
        icon = "✅" if step.get("success", True) else "❌"
        print(f"  {icon} {step.get('agent_name', '?')} - {step.get('action', '?')} ({step.get('latency_seconds', 0):.1f}s)")

    # Save report if requested
    if args.output:
        output_path = Path(args.output)
        if output_path.suffix == ".json":
            output_data = {
                "topic": args.topic,
                "report": report,
                "citations": citations,
                "metrics": result.get("metrics", {}),
                "elapsed_seconds": round(elapsed, 2),
            }
            with open(output_path, "w") as f:
                json.dump(output_data, f, indent=2)
        else:
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(report)
                if citations:
                    f.write("\n\n--- Citations ---\n")
                    for c in citations:
                        f.write(f"  • {c}\n")
        print(f"\nReport saved to {output_path}")


if __name__ == "__main__":
    main()
