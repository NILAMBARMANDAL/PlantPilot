"""Turn classified page blocks (text / table / figure) into retrieval Chunks.

Text is grouped into ~chunk_max_chars windows with a small character overlap
(standard RAG chunking); tables and figures each become their own chunk
(captioned via vlm_caption / ocr), since splitting a table's rows across
chunk boundaries would destroy its meaning.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .ocr import extract_text
from .pdf_loader import RawPage, load_pdf
from .vlm_caption import caption_figure, caption_table


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    page: int
    kind: str  # "text" | "table" | "figure"
    text: str  # the text actually indexed/retrieved
    source_excerpt: str  # raw extracted content (table cells, OCR'd text, ...)


def _make_chunk_id(doc_id: str, page: int, idx: int) -> str:
    raw = f"{doc_id}:{page}:{idx}"
    return hashlib.sha1(raw.encode()).hexdigest()[:12]


def _chunk_text_block(text: str, max_chars: int, overlap: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
    return chunks


def chunk_page(
    page: RawPage, ocr_backend: str = "direct", vlm_backend: str = "heuristic", max_chars: int = 800, overlap: int = 120
) -> list[Chunk]:
    chunks = []
    idx = 0
    text_buffer = ""

    def flush_text_buffer():
        nonlocal idx, text_buffer
        if text_buffer.strip():
            for piece in _chunk_text_block(text_buffer.strip(), max_chars, overlap):
                chunks.append(
                    Chunk(
                        chunk_id=_make_chunk_id(page.doc_id, page.page_number, idx),
                        doc_id=page.doc_id,
                        page=page.page_number,
                        kind="text",
                        text=piece,
                        source_excerpt=piece,
                    )
                )
                idx += 1
        text_buffer = ""

    for block in page.blocks:
        if block.kind == "text":
            text_buffer += ("\n\n" if text_buffer else "") + block.text
            continue

        flush_text_buffer()
        if block.kind == "table":
            raw = extract_text(block, page, backend=ocr_backend)
            caption = caption_table(block, page, backend=vlm_backend)
            indexed_text = f"{caption}\n\n{raw}"
            chunks.append(
                Chunk(
                    chunk_id=_make_chunk_id(page.doc_id, page.page_number, idx),
                    doc_id=page.doc_id,
                    page=page.page_number,
                    kind="table",
                    text=indexed_text,
                    source_excerpt=raw,
                )
            )
        elif block.kind == "figure":
            raw = extract_text(block, page, backend=ocr_backend)
            caption = caption_figure(block, page, backend=vlm_backend)
            indexed_text = f"{caption}\n\n{raw}".strip()
            chunks.append(
                Chunk(
                    chunk_id=_make_chunk_id(page.doc_id, page.page_number, idx),
                    doc_id=page.doc_id,
                    page=page.page_number,
                    kind="figure",
                    text=indexed_text,
                    source_excerpt=raw,
                )
            )
        idx += 1

    flush_text_buffer()
    return chunks


def chunk_pdf(path: str | Path, ocr_backend: str = "direct", vlm_backend: str = "heuristic", **chunk_kwargs) -> list[Chunk]:
    pages = load_pdf(path)
    all_chunks = []
    for page in pages:
        all_chunks.extend(chunk_page(page, ocr_backend=ocr_backend, vlm_backend=vlm_backend, **chunk_kwargs))
    return all_chunks


def save_chunks(chunks: list[Chunk], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump([asdict(c) for c in chunks], f, indent=2)


def load_chunks(path: str | Path) -> list[Chunk]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return [Chunk(**d) for d in data]
