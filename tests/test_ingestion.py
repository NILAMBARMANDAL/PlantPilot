import tempfile
from pathlib import Path

from src.plantpilot.ingestion.chunking import chunk_pdf
from src.plantpilot.ingestion.pdf_loader import load_pdf
from src.plantpilot.ingestion.sample_docs import generate_sample_docs


def test_generate_sample_docs_creates_real_pdfs():
    with tempfile.TemporaryDirectory() as tmp:
        paths = generate_sample_docs(tmp)
        assert len(paths) == 3
        for p in paths:
            assert p.exists()
            assert p.stat().st_size > 1000  # a real PDF, not an empty stub


def test_pdf_loader_classifies_table_and_figure():
    with tempfile.TemporaryDirectory() as tmp:
        paths = generate_sample_docs(tmp)
        pages = load_pdf(paths[0])  # sds_nh3_storage.pdf
        kinds = {b.kind for p in pages for b in p.blocks}
        assert "text" in kinds
        assert "table" in kinds
        assert "figure" in kinds


def test_table_extraction_has_correct_shape():
    with tempfile.TemporaryDirectory() as tmp:
        paths = generate_sample_docs(tmp)
        pages = load_pdf(paths[1])  # equipment_manual_sbr2.pdf
        tables = [b for p in pages for b in p.blocks if b.kind == "table"]
        assert len(tables) == 1
        assert len(tables[0].table_rows) == 6  # header + 5 phases
        assert len(tables[0].table_rows[0]) == 3


def test_chunking_produces_chunks_of_each_kind():
    with tempfile.TemporaryDirectory() as tmp:
        paths = generate_sample_docs(tmp)
        chunks = chunk_pdf(paths[0])
        kinds = {c.kind for c in chunks}
        assert "text" in kinds
        assert "table" in kinds
        assert "figure" in kinds
        for c in chunks:
            assert c.text.strip()
            assert c.doc_id == paths[0].stem
