#!/usr/bin/env python
"""一键跑研究任务 + 自动更新评估集 + 跑评估。

Usage:
    python scripts/run_and_eval.py --topic "LLM agents" --max-papers 3
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.tools.paper_store import PaperStore


def main():
    topic = sys.argv[sys.argv.index("--topic") + 1] if "--topic" in sys.argv else "LLM agents"
    max_papers = int(sys.argv[sys.argv.index("--max-papers") + 1]) if "--max-papers" in sys.argv else 3

    project_dir = Path(__file__).resolve().parent.parent

    # Step 1: 跑研究任务
    print("=" * 60)
    print(f"Step 1: 跑研究任务 — topic='{topic}', max_papers={max_papers}")
    print("=" * 60)
    result = subprocess.run(
        [sys.executable, "scripts/run_research_task.py",
         "--topic", topic, "--max-papers", str(max_papers), "--output", "report.txt"],
        cwd=project_dir,
        capture_output=True, text=True,
    )
    print(result.stdout)
    if result.returncode != 0:
        print(f"研究任务失败: {result.stderr}")
        sys.exit(1)

    # Step 2: 从 PaperStore 读取真实论文 ID
    print("=" * 60)
    print("Step 2: 读取索引中的真实论文 ID")
    print("=" * 60)
    store = PaperStore()
    papers = store.list_papers()
    paper_ids = [p.paper_id for p in papers]

    if not paper_ids:
        print("PaperStore 中没有论文，跳过评估更新。")
        sys.exit(1)

    print(f"索引中的论文 ({len(paper_ids)}):")
    for pid in paper_ids:
        print(f"  • {pid}")

    # Step 3: 生成动态 eval set
    print("\n" + "=" * 60)
    print("Step 3: 生成动态评估集")
    print("=" * 60)
    eval_data = []
    for i, pid in enumerate(paper_ids[:5]):
        eval_data.append({
            "query": f"Papers related to {topic}",
            "relevant_paper_ids": [pid],
            "expected_keywords": topic.lower().split(),
            "answerable": True,
        })

    eval_path = project_dir / "data" / "dynamic_eval_set.json"
    with open(eval_path, "w") as f:
        json.dump(eval_data, f, indent=2)
    print(f"已生成 {len(eval_data)} 条评估样本 → {eval_path}")

    # Step 4: 跑评估
    print("\n" + "=" * 60)
    print("Step 4: 跑评估")
    print("=" * 60)
    result = subprocess.run(
        [sys.executable, "-m", "backend.evaluation.run_eval",
         "--eval-file", str(eval_path), "--top-k", "5"],
        cwd=project_dir,
        capture_output=True, text=True,
    )
    print(result.stdout)
    if result.stderr:
        print("STDERR:", result.stderr[:500])


if __name__ == "__main__":
    main()
