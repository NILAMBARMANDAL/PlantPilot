"""Hybrid BM25 + dense retrieval via Reciprocal Rank Fusion (RRF).

RRF (Cormack, Clarke & Buettcher, 2009) combines two differently-scaled
ranked lists without needing to normalise or weight raw scores against each
other: score(doc) = sum over systems of 1 / (rank_constant + rank(doc)).
It's a standard, robust choice for combining lexical (BM25) and semantic
(dense) retrieval.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..ingestion.chunking import Chunk
from .index import HybridIndex, embed_query, tokenize


@dataclass
class SearchResult:
    chunk: Chunk
    score: float
    bm25_rank: int | None
    dense_rank: int | None


def _ranked_indices_bm25(index: HybridIndex, query: str, top_n: int) -> list[int]:
    scores = index.bm25.get_scores(tokenize(query))
    return list(np.argsort(scores)[::-1][:top_n])


def _ranked_indices_dense(index: HybridIndex, query: str, top_n: int) -> list[int]:
    q_vec = embed_query(index, query)
    sims = index.dense_vectors @ q_vec
    return list(np.argsort(sims)[::-1][:top_n])


def hybrid_search(index: HybridIndex, query: str, top_k: int = 20, rrf_constant: int = 60) -> list[SearchResult]:
    pool_n = max(top_k * 3, 50)
    bm25_ranked = _ranked_indices_bm25(index, query, pool_n)
    dense_ranked = _ranked_indices_dense(index, query, pool_n)

    bm25_rank_of = {idx: rank for rank, idx in enumerate(bm25_ranked)}
    dense_rank_of = {idx: rank for rank, idx in enumerate(dense_ranked)}

    all_candidates = set(bm25_rank_of) | set(dense_rank_of)
    scored = []
    for idx in all_candidates:
        br = bm25_rank_of.get(idx)
        dr = dense_rank_of.get(idx)
        rrf_score = (1.0 / (rrf_constant + br + 1) if br is not None else 0.0) + (
            1.0 / (rrf_constant + dr + 1) if dr is not None else 0.0
        )
        scored.append(SearchResult(chunk=index.chunks[idx], score=rrf_score, bm25_rank=br, dense_rank=dr))

    scored.sort(key=lambda r: r.score, reverse=True)
    return scored[:top_k]
