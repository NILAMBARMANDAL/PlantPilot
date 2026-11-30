"""Ingest the sample PDFs (generating them first if missing) into a chunk
store + hybrid search index.

Usage: python scripts/ingest.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.plantpilot.config import settings
from src.plantpilot.ingestion.chunking import chunk_pdf
from src.plantpilot.ingestion.sample_docs import generate_sample_docs
from src.plantpilot.retrieval.index import build_index, save_index


def main() -> None:
    pdf_paths = list(settings.sample_docs_dir.glob("*.pdf"))
    if not pdf_paths:
        print(f"No PDFs found in {settings.sample_docs_dir}, generating the sample corpus ...")
        pdf_paths = generate_sample_docs(settings.sample_docs_dir)

    all_chunks = []
    for path in pdf_paths:
        chunks = chunk_pdf(path, ocr_backend=settings.ocr_backend, vlm_backend=settings.vlm_backend)
        print(f"  {path.name}: {len(chunks)} chunks")
        all_chunks.extend(chunks)

    print(f"Building hybrid index over {len(all_chunks)} chunks ...")
    index = build_index(all_chunks)
    print(f"  dense backend: {index.dense_backend}")

    chunks_path = settings.index_dir / "chunks.json"
    index_path = settings.index_dir / "index.pkl"
    save_index(index, chunks_path, index_path)
    print(f"Saved to {chunks_path} and {index_path}")


if __name__ == "__main__":
    main()
