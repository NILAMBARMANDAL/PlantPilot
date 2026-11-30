"""Compare the local Ollama backend against Gemini on accuracy, latency, and
cost, over the hand-labelled eval set.

Usage: python scripts/compare_llms.py

Requires, for each backend to actually run (otherwise it's skipped with a
clear message - this never hard-fails just because one backend isn't set up):
  - Ollama: a local server running (`ollama serve`) with a model pulled
    (`ollama pull llama3.1`, or set PLANTPILOT_OLLAMA_MODEL to match whatever
    you pulled).
  - Gemini: GEMINI_API_KEY set in the environment or .env file.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import requests

from src.plantpilot.agent.graph import run_agent
from src.plantpilot.config import settings
from src.plantpilot.eval.eval_set import load_eval_set
from src.plantpilot.eval.metrics import keyword_recall
from src.plantpilot.retrieval.index import load_index

# Approximate public per-token pricing (USD) as of the model's release notes -
# update these if you're reading this much later; the point is to show the
# *shape* of the cost comparison (local = free, hosted = per-token), not to
# be a precise, current price list.
GEMINI_PRICE_PER_1K_INPUT_TOKENS = 0.000075
GEMINI_PRICE_PER_1K_OUTPUT_TOKENS = 0.0003


def _ollama_available() -> bool:
    try:
        resp = requests.get(f"{settings.ollama_host}/api/tags", timeout=3)
        return resp.status_code == 200
    except Exception:
        return False


def _gemini_available() -> bool:
    return bool(settings.gemini_api_key)


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)  # ~4 chars/token, the usual rough rule of thumb


def _run_backend(backend_name: str, index, items) -> dict:
    per_item = []
    for item in items:
        start = time.perf_counter()
        state = run_agent(index, item.question, llm_backend=backend_name, retrieval_top_k=settings.retrieval_top_k, rerank_top_k=settings.rerank_top_k)
        latency = time.perf_counter() - start
        kw_recall = keyword_recall(state["answer"], item.gold_answer_keywords)
        per_item.append(
            {
                "id": item.id,
                "latency_seconds": latency,
                "keyword_recall": kw_recall,
                "backend_used": state.get("llm_backend_used"),
                "answer": state["answer"],
            }
        )

    avg_latency = sum(p["latency_seconds"] for p in per_item) / len(per_item)
    valid_recalls = [p["keyword_recall"] for p in per_item if p["keyword_recall"] == p["keyword_recall"]]
    avg_keyword_recall = sum(valid_recalls) / len(valid_recalls) if valid_recalls else None

    if backend_name == "gemini":
        # Rough cost estimate: context + question as input, answer as output.
        est_cost = sum(
            _estimate_tokens(item.question) / 1000 * GEMINI_PRICE_PER_1K_INPUT_TOKENS
            + _estimate_tokens(p["answer"]) / 1000 * GEMINI_PRICE_PER_1K_OUTPUT_TOKENS
            for item, p in zip(items, per_item)
        )
    else:
        est_cost = 0.0

    return {
        "backend": backend_name,
        "avg_latency_seconds": avg_latency,
        "avg_keyword_recall": avg_keyword_recall,
        "estimated_cost_usd": est_cost,
        "per_item": per_item,
    }


def main() -> None:
    chunks_path = settings.index_dir / "chunks.json"
    index_path = settings.index_dir / "index.pkl"
    if not chunks_path.exists():
        raise SystemExit("No index found - run `python scripts/ingest.py` first.")

    index = load_index(chunks_path, index_path)
    items = load_eval_set(settings.eval_dir / "qa_eval.json")
    items = [i for i in items if i.route == "retrieval"]  # the comparison is about answer generation, not the calc tools

    results = {}

    if _ollama_available():
        print(f"Running eval set through Ollama ({settings.ollama_model}) ...")
        results["ollama"] = _run_backend("ollama", index, items)
    else:
        print(
            f"Skipping Ollama: no server reachable at {settings.ollama_host}. "
            "Start one with `ollama serve` and pull a model, e.g. `ollama pull llama3.1`."
        )

    if _gemini_available():
        print("Running eval set through Gemini ...")
        results["gemini"] = _run_backend("gemini", index, items)
    else:
        print("Skipping Gemini: GEMINI_API_KEY is not set (add it to .env or your environment).")

    if not results:
        print("\nNeither backend is available - nothing to compare. See the messages above.")
        return

    print("\n--- Summary ---")
    for name, r in results.items():
        recall_str = f"{r['avg_keyword_recall']:.3f}" if r["avg_keyword_recall"] is not None else "n/a"
        print(f"{name:8s}  avg_latency={r['avg_latency_seconds']:.2f}s  avg_keyword_recall={recall_str}  est_cost=${r['estimated_cost_usd']:.5f}")

    out_path = settings.eval_dir / "llm_comparison_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nFull report written to {out_path}")


if __name__ == "__main__":
    main()
