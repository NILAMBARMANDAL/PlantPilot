"""Retrieval and answer-quality metrics for the hand-labelled eval set."""
from __future__ import annotations

from ..retrieval.hybrid import SearchResult
from .eval_set import EvalItem


def recall_at_k(results: list[SearchResult], relevant_doc_ids: list[str], k: int) -> float:
    if not relevant_doc_ids:
        return float("nan")  # not applicable (e.g. calculation-route questions)
    retrieved_doc_ids = {r.chunk.doc_id for r in results[:k]}
    hit = any(doc_id in retrieved_doc_ids for doc_id in relevant_doc_ids)
    return 1.0 if hit else 0.0


def keyword_recall(answer: str, keywords: list[str]) -> float:
    if not keywords:
        return float("nan")
    answer_lower = answer.lower()
    hits = sum(1 for kw in keywords if kw.lower() in answer_lower)
    return hits / len(keywords)


def refusal_correctness(item: EvalItem, verdict: str) -> bool:
    """For an unanswerable question, the system SHOULD refuse; for an
    answerable one, it should NOT refuse."""
    refused = verdict == "refused"
    return refused if not item.answerable else not refused
