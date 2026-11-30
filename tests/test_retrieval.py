import tempfile

from src.plantpilot.ingestion.chunking import chunk_pdf
from src.plantpilot.ingestion.sample_docs import generate_sample_docs
from src.plantpilot.retrieval.hybrid import hybrid_search
from src.plantpilot.retrieval.index import build_index
from src.plantpilot.retrieval.reranker import rerank


def _build_test_index():
    tmp = tempfile.mkdtemp()
    paths = generate_sample_docs(tmp)
    all_chunks = []
    for p in paths:
        all_chunks.extend(chunk_pdf(p))
    return build_index(all_chunks, prefer_sentence_transformers=False)  # keep tests fast/dependency-light


def test_hybrid_search_finds_relevant_chunk():
    index = _build_test_index()
    results = hybrid_search(index, "ammonia IDLH threshold", top_k=5)
    assert len(results) > 0
    assert any("sds_nh3_storage" == r.chunk.doc_id for r in results)


def test_rerank_keeps_relevant_result_near_top():
    index = _build_test_index()
    pool = hybrid_search(index, "aeration dissolved oxygen setpoint", top_k=10)
    reranked = rerank("aeration dissolved oxygen setpoint", pool, top_k=3)
    assert len(reranked) <= 3
    assert any("equipment_manual_sbr2" == r.chunk.doc_id for r in reranked)
