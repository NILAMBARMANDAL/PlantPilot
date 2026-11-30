"""Cross-encoder reranking of the hybrid search's candidate pool.

A cross-encoder (sentence-transformers CrossEncoder) jointly encodes
(query, candidate) pairs, which is slower but meaningfully more accurate
than bi-encoder/BM25 fusion scores alone - the standard "retrieve many,
rerank few" pattern. Without sentence-transformers installed, falls back to
a lexical-overlap re-scorer (Jaccard-ish overlap of non-trivial query/chunk
tokens) - a real, if weaker, relevance signal.
"""
from __future__ import annotations

from .hybrid import SearchResult
from .index import tokenize

_STOPWORDS = {
    "the", "a", "an", "of", "to", "in", "on", "for", "and", "or", "is", "are", "what", "how",
    "does", "do", "with", "at", "by", "it", "this", "that", "be", "was", "were",
}

_cross_encoder_cache = {}


def _try_load_cross_encoder():
    if "model" in _cross_encoder_cache:
        return _cross_encoder_cache["model"]
    try:
        from sentence_transformers import CrossEncoder

        model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    except Exception:
        model = None
    _cross_encoder_cache["model"] = model
    return model


def _lexical_overlap_score(query: str, text: str) -> float:
    q_tokens = {t for t in tokenize(query) if t not in _STOPWORDS}
    c_tokens = {t for t in tokenize(text) if t not in _STOPWORDS}
    if not q_tokens:
        return 0.0
    return len(q_tokens & c_tokens) / len(q_tokens)


def rerank(query: str, results: list[SearchResult], top_k: int = 5) -> list[SearchResult]:
    if not results:
        return []

    model = _try_load_cross_encoder()
    if model is not None:
        pairs = [(query, r.chunk.text) for r in results]
        scores = model.predict(pairs)
        for r, s in zip(results, scores):
            r.score = float(s)
    else:
        for r in results:
            r.score = _lexical_overlap_score(query, r.chunk.text)

    results = sorted(results, key=lambda r: r.score, reverse=True)
    return results[:top_k]
