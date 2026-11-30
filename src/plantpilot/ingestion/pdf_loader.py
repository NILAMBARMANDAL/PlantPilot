"""Load a PDF into classified per-page blocks: text, table, or figure.

Table detection uses PyMuPDF's own native table-finder (a real, non-trivial
line/whitespace-based table-structure algorithm - not a hand-rolled
heuristic). Figure detection clusters the page's vector drawing paths (or
raster image XObjects) into bounding regions. Together these are the
"heuristic" (no-GPU, no-extra-install) layout backend; `layout.py` provides
the alternative YOLO-based backend for when a visual, model-driven detector
is wanted instead (e.g. for scanned documents where there's no text layer to
reason about structurally).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pymupdf


@dataclass
class Block:
    bbox: tuple[float, float, float, float]
    kind: str  # "text" | "table" | "figure"
    text: str = ""
    table_rows: list[list[str]] | None = None
    # For figure/table blocks: any text objects the page draws *inside* that
    # region (axis labels, in-diagram captions) - real content, not something
    # to silently discard just because it isn't a free-standing paragraph.
    embedded_text: str = ""


@dataclass
class RawPage:
    doc_id: str
    page_number: int  # 1-indexed
    width: float
    height: float
    blocks: list[Block] = field(default_factory=list)
    full_text: str = ""
    image_png_bytes: bytes | None = None


def _bbox_overlaps(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    return not (ax1 <= bx0 or bx1 <= ax0 or ay1 <= by0 or by1 <= ay0)


def _cluster_drawing_bboxes(drawings: list[dict], gap: float = 50.0) -> list[tuple[float, float, float, float]]:
    """Merge nearby vector-drawing path bboxes into a small number of figure
    regions (a simple greedy union-by-proximity clustering)."""
    rects = [d["rect"] for d in drawings if d.get("rect") is not None and d["rect"].get_area() > 100]
    clusters: list[list[float]] = []
    for r in rects:
        bbox = [r.x0, r.y0, r.x1, r.y1]
        merged = False
        for c in clusters:
            if not (bbox[2] + gap < c[0] or c[2] + gap < bbox[0] or bbox[3] + gap < c[1] or c[3] + gap < bbox[1]):
                c[0], c[1] = min(c[0], bbox[0]), min(c[1], bbox[1])
                c[2], c[3] = max(c[2], bbox[2]), max(c[3], bbox[3])
                merged = True
                break
        if not merged:
            clusters.append(bbox)
    return [tuple(c) for c in clusters]


def load_pdf(path: str | Path, render_images: bool = True, zoom: float = 2.0) -> list[RawPage]:
    path = Path(path)
    doc_id = path.stem
    pages: list[RawPage] = []

    with pymupdf.open(path) as doc:
        for page_index in range(len(doc)):
            page = doc[page_index]
            text_dict = page.get_text("dict")

            table_finder = page.find_tables()
            table_blocks = []
            table_bboxes = []
            for table in table_finder.tables:
                rows = table.extract()
                table_blocks.append(Block(bbox=tuple(table.bbox), kind="table", table_rows=rows))
                table_bboxes.append(tuple(table.bbox))

            drawings = [
                d
                for d in page.get_drawings()
                if d.get("rect") is None or not any(_bbox_overlaps(tuple(d["rect"]), tb) for tb in table_bboxes)
            ]
            figure_bboxes = _cluster_drawing_bboxes(drawings)
            figure_blocks = [Block(bbox=bbox, kind="figure") for bbox in figure_bboxes]
            non_text_blocks = table_blocks + figure_blocks

            text_blocks = []
            for b in text_dict.get("blocks", []):
                bbox = tuple(b["bbox"])
                if b.get("type") == 1:  # raster image XObject
                    figure_blocks.append(Block(bbox=bbox, kind="figure"))
                    non_text_blocks.append(figure_blocks[-1])
                    continue
                text = "\n".join(
                    "".join(span["text"] for span in line["spans"]) for line in b.get("lines", [])
                ).strip()
                if not text:
                    continue
                container = next((nt for nt in non_text_blocks if _bbox_overlaps(bbox, nt.bbox)), None)
                if container is not None:
                    container.embedded_text = (container.embedded_text + "\n" + text).strip()
                else:
                    text_blocks.append(Block(bbox=bbox, kind="text", text=text))

            blocks = text_blocks + table_blocks + figure_blocks
            blocks.sort(key=lambda blk: (blk.bbox[1], blk.bbox[0]))  # reading order, top-to-bottom

            image_bytes = None
            if render_images:
                pix = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom))
                image_bytes = pix.tobytes("png")

            pages.append(
                RawPage(
                    doc_id=doc_id,
                    page_number=page_index + 1,
                    width=page.rect.width,
                    height=page.rect.height,
                    blocks=blocks,
                    full_text=page.get_text(),
                    image_png_bytes=image_bytes,
                )
            )
    return pages


if __name__ == "__main__":
    import sys

    from ..config import settings

    target = Path(sys.argv[1]) if len(sys.argv) > 1 else next(settings.sample_docs_dir.glob("*.pdf"))
    pages = load_pdf(target)
    for p in pages:
        print(f"--- {p.doc_id} page {p.page_number} ({len(p.blocks)} blocks) ---")
        for b in p.blocks:
            if b.kind == "table":
                preview = f"<table {len(b.table_rows)}x{len(b.table_rows[0]) if b.table_rows else 0}>"
            elif b.kind == "figure":
                preview = "<figure>"
            else:
                preview = b.text[:60].replace("\n", " ")
            print(f"  [{b.kind}] {preview}")
