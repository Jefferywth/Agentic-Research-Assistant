"""Citation graph utilities using NetworkX.

Builds a related-paper graph based on shared categories,
authors, and semantic similarity.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import networkx as nx

from backend.schemas import Paper

logger = logging.getLogger(__name__)


def build_graph(papers: list[Paper]) -> nx.Graph:
    """Build a weighted graph from a list of papers.

    Edge weights are based on:
    - Shared categories (weight: 1 per shared category)
    - Shared authors (weight: 1 per shared author)

    Args:
        papers: List of Paper objects.

    Returns:
        A NetworkX Graph with paper_id nodes.
    """
    graph = nx.Graph()
    if not papers:
        return graph

    for paper in papers:
        graph.add_node(
            paper.paper_id,
            title=paper.title,
            authors=paper.authors,
            categories=paper.categories,
        )

    for i in range(len(papers)):
        for j in range(i + 1, len(papers)):
            a, b = papers[i], papers[j]
            weight = 0.0

            # Shared categories
            shared_cats = set(a.categories) & set(b.categories)
            weight += len(shared_cats)

            # Shared authors
            shared_authors = set(a.authors) & set(b.authors)
            weight += len(shared_authors)

            if weight > 0:
                graph.add_edge(a.paper_id, b.paper_id, weight=weight)

    logger.info(
        "Built citation graph: %d nodes, %d edges",
        graph.number_of_nodes(),
        graph.number_of_edges(),
    )
    return graph


def export_graph_json(graph: nx.Graph) -> str:
    """Export the graph as a JSON string for frontend visualization."""
    data = nx.node_link_data(graph)
    return json.dumps(data, indent=2)
