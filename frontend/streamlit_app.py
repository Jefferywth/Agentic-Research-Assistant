"""Streamlit frontend for Agentic Research Assistant.

Usage:
    streamlit run frontend/streamlit_app.py

Requires the FastAPI backend running at the configured API_BASE_URL.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx
import streamlit as st

# Ensure project root is on sys.path for imports
_project_root = str(Path(__file__).resolve().parent.parent)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from frontend.components import (
    display_evidence,
    display_metrics,
    display_papers_table,
    display_trace,
    metric_card,
)

# ── Page config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Agentic Research Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_BASE_URL = "http://localhost:8000"


# ── Helpers ──────────────────────────────────────────────────────────────────


def api_get(path: str) -> dict[str, Any] | None:
    """Call a GET endpoint and return JSON, or None on failure."""
    try:
        with httpx.Client(timeout=10) as client:
            resp = client.get(f"{API_BASE_URL}{path}")
            resp.raise_for_status()
            return resp.json()
    except httpx.HTTPError as e:
        st.error(f"API error: {e}")
        return None


def api_post(path: str, payload: dict[str, Any]) -> dict[str, Any] | None:
    """Call a POST endpoint and return JSON, or None on failure."""
    try:
        with httpx.Client(timeout=300) as client:
            resp = client.post(f"{API_BASE_URL}{path}", json=payload)
            resp.raise_for_status()
            return resp.json()
    except httpx.HTTPError as e:
        detail = _extract_detail(e)
        st.error(f"API error: {detail}")
        return None


def _extract_detail(error: httpx.HTTPError) -> str:
    """Try to extract a detail message from an HTTP error response."""
    try:
        if error.response is not None:
            body = error.response.json()
            return body.get("detail", str(error))
    except Exception:
        pass
    return str(error)


def check_backend() -> bool:
    """Check if the backend is reachable."""
    result = api_get("/health")
    if result:
        return True
    return False


# ── Sidebar ──────────────────────────────────────────────────────────────────

st.sidebar.title("📚 Research Assistant")
st.sidebar.markdown("---")

with st.sidebar:
    api_url = st.text_input("API Base URL", value=API_BASE_URL, key="api_url")
    if api_url != API_BASE_URL:
        API_BASE_URL = api_url.rstrip("/")

    if st.button("Check Connection", use_container_width=True):
        with st.spinner("Checking..."):
            result = api_get("/health")
            if result:
                st.success(f"✅ Connected (v{result.get('version', '?')})")
            else:
                st.error("❌ Backend not reachable")

    st.markdown("---")
    st.markdown(
        "**Agentic Research Assistant**\n\n"
        "An agentic LLM system for scientific literature review.\n\n"
        "Built with FastAPI + LangGraph + Streamlit"
    )
    st.caption(f"Session started {datetime.now().strftime('%H:%M')}")

# ── Main content ─────────────────────────────────────────────────────────────

st.title("📚 Agentic Research Assistant")
st.markdown(
    "An agentic system for **scientific literature review** — "
    "search papers, retrieve evidence, generate citation-aware reports, "
    "and evaluate reliability."
)

tabs = st.tabs(["🔬 Research Report", "💬 Paper QA", "📊 Evaluation"])


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1: Research Report
# ═══════════════════════════════════════════════════════════════════════════════

with tabs[0]:
    st.subheader("Generate Literature Review")
    st.markdown(
        "Enter a research topic. The agent will search for papers, "
        "analyze them, and produce a structured review with citations."
    )

    col1, col2 = st.columns([3, 1])
    with col1:
        topic = st.text_input(
            "Research Topic",
            value="Recent progress on LLM-based autonomous agents",
            placeholder="e.g., LLM agents, RAG, chain-of-thought...",
        )
    with col2:
        depth = st.selectbox("Depth", options=["quick", "standard", "deep"], index=1)

    col1, col2, col3 = st.columns(3)
    with col1:
        max_papers = st.number_input("Max Papers", min_value=1, max_value=50, value=10)
    with col2:
        include_pdf = st.checkbox("Include PDF Parsing", value=False, help="Download and parse PDFs (slower)")
    with col3:
        run_research = st.button("🚀 Run Research", type="primary", use_container_width=True)

    if run_research:
        if not topic.strip():
            st.warning("Please enter a research topic.")
        else:
            with st.spinner("Running research workflow — this may take a few minutes..."):
                progress_bar = st.progress(0, text="Initializing...")
                try:
                    payload = {
                        "topic": topic.strip(),
                        "max_papers": int(max_papers),
                        "include_pdf": include_pdf,
                        "depth": depth,
                    }
                    progress_bar.progress(20, text="Running agent workflow...")
                    result = api_post("/research/run", payload)
                    progress_bar.progress(80, text="Processing results...")

                    if result:
                        st.success("Research report generated!")
                        progress_bar.progress(100, text="Done")
                        st.session_state["research_result"] = result
                    else:
                        progress_bar.empty()
                except Exception as e:
                    progress_bar.empty()
                    st.error(f"Research workflow failed: {e}")

    # Display results from session state
    if "research_result" in st.session_state and st.session_state["research_result"]:
        result = st.session_state["research_result"]

        # Report section
        st.markdown("---")
        report_tab1, report_tab2, report_tab3, report_tab4 = st.tabs(
            ["📝 Report", "📄 Papers", "📋 Trace", "📊 Metrics"]
        )

        with report_tab1:
            report_text = result.get("report", "No report generated.")
            st.markdown(report_text)

            citations = result.get("citations", [])
            if citations:
                st.markdown("---")
                st.markdown("**Citations**")
                st.markdown(", ".join(f"`{c}`" for c in citations))

            # Download button
            report_data = {
                "topic": result.get("topic", ""),
                "report": report_text,
                "citations": citations,
                "generated_at": datetime.now().isoformat(),
            }
            st.download_button(
                label="📥 Download Report (JSON)",
                data=json.dumps(report_data, indent=2),
                file_name=f"research_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json",
            )

        with report_tab2:
            papers = result.get("papers", [])
            display_papers_table(papers)

        with report_tab3:
            trace = result.get("trace", [])
            display_trace(trace)

        with report_tab4:
            metrics = result.get("metrics", {})
            if metrics:
                col1, col2, col3 = st.columns(3)
                with col1:
                    metric_card("Tool Calls", metrics.get("num_tool_calls", 0))
                with col2:
                    metric_card("Latency", metrics.get("latency_seconds", 0.0), suffix="s")
                with col3:
                    metric_card("Papers Found", metrics.get("num_papers", 0))
            else:
                st.info("No metrics available.")

    else:
        st.info("Run a research task to see results here.")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2: Paper QA
# ═══════════════════════════════════════════════════════════════════════════════

with tabs[1]:
    st.subheader("Ask a Question About Indexed Papers")
    st.markdown(
        "Ask a question about papers in the local knowledge base. "
        "The system retrieves relevant evidence and generates a grounded answer."
    )

    col1, col2 = st.columns([3, 1])
    with col1:
        question = st.text_input(
            "Your Question",
            placeholder="e.g., What are the main limitations of LLM agents?",
        )
    with col2:
        top_k = st.number_input("Top-K Evidence", min_value=1, max_value=20, value=5)

    ask = st.button("💬 Ask Question", type="primary", use_container_width=True)

    if ask:
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Retrieving evidence and generating answer..."):
                result = api_post(
                    "/research/ask",
                    {"question": question.strip(), "top_k": int(top_k)},
                )

            if result:
                st.session_state["qa_result"] = result

    if "qa_result" in st.session_state and st.session_state["qa_result"]:
        result = st.session_state["qa_result"]

        # Answer
        st.markdown("---")
        st.subheader("Answer")

        # Confidence indicator
        confidence = result.get("confidence", 0.0)
        if confidence >= 0.7:
            st.success(f"Confidence: {confidence:.2f}")
        elif confidence >= 0.3:
            st.warning(f"Confidence: {confidence:.2f}")
        else:
            st.error(f"Confidence: {confidence:.2f}")

        st.markdown(result.get("answer", "No answer generated."))

        # Warnings
        warnings = result.get("warnings", [])
        if warnings:
            for w in warnings:
                st.warning(w)

        # Citations
        citations = result.get("citations", [])
        if citations:
            st.markdown("**Citations:** " + ", ".join(f"`{c}`" for c in citations))

        # Evidence
        st.markdown("---")
        evidence = result.get("evidence", [])
        display_evidence(evidence)

    else:
        st.info("Ask a question to get started.")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3: Evaluation
# ═══════════════════════════════════════════════════════════════════════════════

with tabs[2]:
    st.subheader("Evaluation Suite")
    st.markdown(
        "Run evaluation metrics for retrieval accuracy, citation validity, "
        "hallucination rate, and tool success."
    )

    col1, col2 = st.columns([3, 1])
    with col1:
        eval_file = st.text_input(
            "Evaluation File Path",
            value="data/sample_eval_set.json",
        )
    with col2:
        eval_top_k = st.number_input("K", min_value=1, max_value=20, value=5)

    run_eval = st.button("📊 Run Evaluation", type="primary", use_container_width=True)

    if run_eval:
        with st.spinner("Running evaluation..."):
            result = api_post(
                "/eval/run",
                {"eval_file": eval_file, "top_k": int(eval_top_k)},
            )

        if result:
            st.success("Evaluation complete!")
            st.session_state["eval_result"] = result

    if "eval_result" in st.session_state and st.session_state["eval_result"]:
        result = st.session_state["eval_result"]

        st.markdown("---")
        st.subheader("Results")

        display_metrics(result)

        if result.get("notes"):
            st.markdown("**Notes:**")
            st.text(result["notes"])

        # Download button
        st.download_button(
            label="📥 Download Results (JSON)",
            data=json.dumps(result, indent=2),
            file_name=f"eval_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json",
        )
    else:
        st.info("Run an evaluation to see metrics here.")


# ── Footer ───────────────────────────────────────────────────────────────────

st.markdown("---")
st.caption(
    "Agentic Research Assistant · Built with FastAPI + LangGraph + Streamlit · "
    "MIT License"
)
