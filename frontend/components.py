"""Reusable Streamlit UI components."""

from __future__ import annotations

from typing import Any

import streamlit as st


def metric_card(label: str, value: float | str, suffix: str = "", help_text: str = ""):
    """Display a styled metric card."""
    if isinstance(value, float):
        display = f"{value:.4f}" if suffix else f"{value:.2f}"
    else:
        display = str(value)
    st.metric(label=f"{label} {suffix}", value=display, help=help_text)


def display_trace(trace: list[dict[str, Any]]):
    """Display agent trace steps in an expandable table."""
    if not trace:
        st.info("No agent trace available.")
        return

    st.subheader("Agent Trace")
    for i, step in enumerate(trace):
        with st.expander(
            f"Step {i + 1}: {step.get('agent_name', 'unknown')} — "
            f"{'✅' if step.get('success', True) else '❌'} "
            f"({step.get('latency_seconds', 0):.1f}s)",
        ):
            st.text(f"Action: {step.get('action', 'N/A')}")
            if step.get("input_summary"):
                st.markdown("**Input:**")
                st.text(step["input_summary"][:500])
            if step.get("output_summary"):
                st.markdown("**Output:**")
                st.text(step["output_summary"][:500])
            if step.get("error"):
                st.error(f"Error: {step['error']}")


def display_papers_table(papers: list[dict[str, Any]]):
    """Display papers in a table format."""
    if not papers:
        st.info("No papers found.")
        return

    st.subheader(f"Papers ({len(papers)})")
    for p in papers:
        with st.expander(f"📄 {p.get('title', 'Untitled')[:100]}"):
            st.markdown(f"**ID:** `{p.get('paper_id', 'N/A')}`")
            st.markdown(f"**Authors:** {', '.join(p.get('authors', [])[:5])}")
            st.markdown(f"**Published:** {p.get('published', 'N/A')}")
            st.markdown(f"**URL:** [{p.get('url', '#')}]({p.get('url', '#')})")
            if p.get("abstract"):
                st.markdown("**Abstract:**")
                st.text(p["abstract"][:500])


def display_evidence(evidence: list[dict[str, Any]]):
    """Display evidence chunks."""
    if not evidence:
        st.info("No evidence retrieved.")
        return

    st.subheader("Evidence")
    for i, e in enumerate(evidence):
        with st.expander(f"#{i + 1}: {e.get('paper_id', 'N/A')} (score: {e.get('score', 0):.3f})"):
            st.text(e.get("text", "")[:500])


def display_metrics(metrics: dict[str, Any]):
    """Display evaluation metrics in columns."""
    if not metrics:
        return

    col1, col2, col3 = st.columns(3)
    with col1:
        metric_card("Recall@K", metrics.get("retrieval_recall_at_k", 0.0))
        metric_card("Precision@K", metrics.get("retrieval_precision_at_k", 0.0))
    with col2:
        metric_card("Citation Accuracy", metrics.get("citation_accuracy", 0.0))
        metric_card("Unsupported Claim Rate", metrics.get("unsupported_claim_rate", 0.0))
    with col3:
        metric_card("Tool Success Rate", metrics.get("tool_success_rate", 0.0))
        metric_card("Latency", metrics.get("latency_seconds", 0.0), suffix="s")
