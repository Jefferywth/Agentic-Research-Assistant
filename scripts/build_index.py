#!/usr/bin/env python
"""Build retrieval index by searching arXiv and indexing paper abstracts.

Usage:
    python scripts/build_index.py --query "LLM agents" --max-papers 20
    python scripts/build_index.py --query "RAG" --max-papers 10 --strategy paragraph
    python scripts/build_index.py --use-cache  (index existing stored papers)
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.config import settings
from backend.logging_config import setup_logging
from backend.retrieval.chunking import chunk_paper
from backend.retrieval.hybrid_retriever import HybridRetriever
from backend.tools.arxiv_search import search_arxiv
from backend.tools.paper_store import PaperStore

setup_logging()
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Build retrieval index from arXiv papers")
    parser.add_argument("--query", type=str, default="LLM agents", help="Search query")
    parser.add_argument("--max-papers", type=int, default=20, help="Maximum papers to fetch")
    parser.add_argument("--strategy", type=str, default="paragraph", choices=["fixed", "paragraph"], help="Chunking strategy")
    parser.add_argument("--chunk-size", type=int, default=512, help="Target tokens per chunk")
    parser.add_argument("--use-cache", action="store_true", help="Use already-stored papers instead of fetching")
    args = parser.parse_args()

    store = PaperStore()
    start = time.time()

    if args.use_cache:
        # Use already-stored papers
        papers = store.list_papers()
        if not papers:
            print("No cached papers found. Run without --use-cache first.")
            return
        print(f"Loaded {len(papers)} papers from cache")
    else:
        # Step 1: Search arXiv
        print(f"Searching arXiv for '{args.query}'...")
        try:
            papers = search_arxiv(args.query, max_results=args.max_papers)
            print(f"  Found {len(papers)} papers ({time.time() - start:.1f}s)")
        except Exception as e:
            logger.error("arXiv search failed: %s", e)
            print(f"  arXiv search failed: {e}")
            # Fall back to cache
            papers = store.list_papers()
            if papers:
                print(f"  Falling back to {len(papers)} cached papers")
            else:
                print("  No cached papers available. Exiting.")
                return

        if not papers:
            print("  No papers found. Exiting.")
            return

        # Step 2: Store papers
        added = store.add_papers(papers)
        print(f"  Stored {added} new papers (total: {store.paper_count})")

    # Step 3: Chunk abstracts
    print("Chunking paper abstracts...")
    all_chunks = []
    for paper in papers:
        chunks = chunk_paper(
            text=paper.abstract,
            paper_id=paper.paper_id,
            title=paper.title,
            strategy=args.strategy,
            chunk_size=args.chunk_size,
        )
        all_chunks.extend(chunks)

    print(f"  Created {len(all_chunks)} chunks from {len(papers)} papers")

    # Step 4: Store chunks
    store.add_chunks(all_chunks)
    print(f"  Stored {len(all_chunks)} chunks")

    # Step 5: Index into hybrid retriever
    print("Indexing into hybrid retriever...")
    retriever = HybridRetriever()
    indexed = retriever.add_chunks(all_chunks)
    print(f"  Indexed {indexed} chunks into hybrid retriever")

    # Step 6: Test retrieval
    print("\n--- Test Retrieval ---")
    test_queries = [
        args.query,
        "main contribution",
        "methodology",
    ]
    for q in test_queries:
        results = retriever.search(q, top_k=3)
        print(f"\nQuery: '{q}'")
        for chunk, score in results:
            print(f"  [{score:.3f}] {chunk.paper_id} | {chunk.text[:80]}...")

    total_time = time.time() - start
    print(f"\nDone. Total time: {total_time:.1f}s")
    print(f"Papers: {store.paper_count}, Chunks: {store.chunk_count}")


if __name__ == "__main__":
    main()
