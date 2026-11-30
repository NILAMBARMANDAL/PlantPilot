"""Builds and persists the hybrid (BM25 + dense) retrieval index.

Dense embeddings use sentence-transformers if installed (real neural
embeddings - see requirements-optional.txt); otherwise falls back to a
TF-IDF + truncated-SVD "dense" embedding built with scikit-learn (a core,
always-installed dependency), which is a real, classic dense-retrieval
technique (latent semantic indexing) - not a stub - just lower-fidelity
than a trained sentence embedder.
"""
from __future__ import annotations

import pickle
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from ..ingestion.chunking import Chunk, load_chunks

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass
class HybridIndex:
    chunks: list[Chunk]
    bm25: BM25Okapi
    dense_backend: str  # "sentence-transformers" | "tfidf-svd"
    dense_vectors: np.ndarray  # (n_chunks, dim), L2-normalised
    dense_model: object  # the embedder / (vectorizer, svd) tuple used to embed new queries


def _try_load_sentence_transformer():
    try:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    except Exception:
        return None


def _build_tfidf_svd(texts: list[str], n_components: int = 128):
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    vectorizer = TfidfVectorizer(tokenizer=tokenize, lowercase=False, max_features=20000)
    tfidf = vectorizer.fit_transform(texts)
    n_components = min(n_components, min(tfidf.shape) - 1) if min(tfidf.shape) > 1 else 1
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    vectors = svd.fit_transform(tfidf)
    return (vectorizer, svd), vectors


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


def build_index(chunks: list[Chunk], prefer_sentence_transformers: bool = True) -> HybridIndex:
    texts = [c.text for c in chunks]
    tokenized = [tokenize(t) for t in texts]
    bm25 = BM25Okapi(tokenized)

    embedder = _try_load_sentence_transformer() if prefer_sentence_transformers else None
    if embedder is not None:
        vectors = embedder.encode(texts, show_progress_bar=False, convert_to_numpy=True)
        return HybridIndex(
            chunks=chunks,
            bm25=bm25,
            dense_backend="sentence-transformers",
            dense_vectors=_l2_normalize(vectors),
            dense_model=embedder,
        )

    (vectorizer, svd), vectors = _build_tfidf_svd(texts)
    return HybridIndex(
        chunks=chunks,
        bm25=bm25,
        dense_backend="tfidf-svd",
        dense_vectors=_l2_normalize(vectors),
        dense_model=(vectorizer, svd),
    )


def embed_query(index: HybridIndex, query: str) -> np.ndarray:
    if index.dense_backend == "sentence-transformers":
        vec = index.dense_model.encode([query], convert_to_numpy=True)
    else:
        vectorizer, svd = index.dense_model
        vec = svd.transform(vectorizer.transform([query]))
    return _l2_normalize(vec)[0]


def save_index(index: HybridIndex, chunks_path: str | Path, index_path: str | Path) -> None:
    from ..ingestion.chunking import save_chunks

    save_chunks(index.chunks, chunks_path)
    index_path = Path(index_path)
    index_path.parent.mkdir(parents=True, exist_ok=True)
    with open(index_path, "wb") as f:
        pickle.dump(
            {
                "bm25": index.bm25,
                "dense_backend": index.dense_backend,
                "dense_vectors": index.dense_vectors,
                "dense_model": None if index.dense_backend == "sentence-transformers" else index.dense_model,
            },
            f,
        )


def load_index(chunks_path: str | Path, index_path: str | Path) -> HybridIndex:
    chunks = load_chunks(chunks_path)
    with open(index_path, "rb") as f:
        data = pickle.load(f)
    dense_model = data["dense_model"]
    if data["dense_backend"] == "sentence-transformers":
        dense_model = _try_load_sentence_transformer()
        if dense_model is None:
            raise RuntimeError(
                "Index was built with sentence-transformers, but it isn't installed in this "
                "environment. Install requirements-optional.txt, or rebuild the index."
            )
    return HybridIndex(
        chunks=chunks,
        bm25=data["bm25"],
        dense_backend=data["dense_backend"],
        dense_vectors=data["dense_vectors"],
        dense_model=dense_model,
    )
