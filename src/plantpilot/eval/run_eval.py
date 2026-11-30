"""Run the hand-labelled eval set through retrieval (pre/post rerank) and the
full agent, and report recall@k, keyword recall, and refusal correctness.

Usage: python -m src.plantpilot.eval.run_eval
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

from ..agent.graph import run_agent
from ..config import settings
from ..retrieval.hybrid import hybrid_search
from ..retrieval.index import HybridIndex, load_index
from ..retrieval.reranker import rerank
from .eval_set import load_eval_set
from .metrics import keyword_recall, recall_at_k, refusal_correctness


def _mean_ignoring_nan(values: list[float]) -> float | None:
    clean = [v for v in values if v == v]  # filters out NaN
    return statistics.mean(clean) if clean else None


def run_evaluation(index: HybridIndex, eval_path: str | Path, llm_backend: str, rerank_k: int = 5) -> dict:
    items = load_eval_set(eval_path)
    per_item = []

    for item in items:
        pre_rerank = hybrid_search(index, item.question, top_k=settings.retrieval_top_k)
        post_rerank = rerank(item.question, list(pre_rerank), top_k=rerank_k)

        recall_pre = recall_at_k(pre_rerank, item.relevant_doc_ids, k=rerank_k)
        recall_post = recall_at_k(post_rerank, item.relevant_doc_ids, k=rerank_k)

        state = run_agent(index, item.question, llm_backend=llm_backend, retrieval_top_k=settings.retrieval_top_k, rerank_top_k=rerank_k)
        kw_recall = keyword_recall(state["answer"], item.gold_answer_keywords)
        refusal_ok = refusal_correctness(item, state["verdict"])
        route_ok = state["route"] == item.route

        per_item.append(
            {
                "id": item.id,
                "question": item.question,
                "recall_at_k_pre_rerank": recall_pre,
                "recall_at_k_post_rerank": recall_post,
                "keyword_recall": kw_recall,
                "refusal_correct": refusal_ok,
                "route_correct": route_ok,
                "route_taken": state["route"],
                "verdict": state["verdict"],
                "answer": state["answer"],
            }
        )

    report = {
        "n_items": len(items),
        "mean_recall_at_k_pre_rerank": _mean_ignoring_nan([p["recall_at_k_pre_rerank"] for p in per_item]),
        "mean_recall_at_k_post_rerank": _mean_ignoring_nan([p["recall_at_k_post_rerank"] for p in per_item]),
        "mean_keyword_recall": _mean_ignoring_nan([p["keyword_recall"] for p in per_item]),
        "refusal_accuracy": sum(p["refusal_correct"] for p in per_item) / len(per_item),
        "route_accuracy": sum(p["route_correct"] for p in per_item) / len(per_item),
        "per_item": per_item,
    }
    return report


def main() -> None:
    chunks_path = settings.index_dir / "chunks.json"
    index_path = settings.index_dir / "index.pkl"
    if not chunks_path.exists():
        raise SystemExit("No index found - run `python scripts/ingest.py` first.")

    index = load_index(chunks_path, index_path)
    report = run_evaluation(index, settings.eval_dir / "qa_eval.json", llm_backend=settings.llm_backend)

    out_path = settings.eval_dir / "eval_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"n_items: {report['n_items']}")
    print(f"recall@k pre-rerank:  {report['mean_recall_at_k_pre_rerank']:.3f}")
    print(f"recall@k post-rerank: {report['mean_recall_at_k_post_rerank']:.3f}")
    print(f"mean keyword recall:  {report['mean_keyword_recall']:.3f}")
    print(f"refusal accuracy:     {report['refusal_accuracy']:.3f}")
    print(f"route accuracy:       {report['route_accuracy']:.3f}")
    print(f"\nFull report written to {out_path}")


if __name__ == "__main__":
    main()
