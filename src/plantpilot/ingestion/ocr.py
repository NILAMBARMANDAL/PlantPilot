"""Pluggable OCR for figure/table crops.

- "direct": for born-digital PDFs (like our generated sample docs, and most
  real SDS/manual PDFs that were produced from Word/LaTeX rather than
  scanned), the text is already embedded in the PDF - no OCR needed, and
  direct extraction is strictly more accurate than OCR. This is the default
  and needs nothing beyond the core requirements.
- "tesseract": for genuinely scanned pages with no text layer, falls back to
  real OCR via pytesseract. Needs `pip install pytesseract pillow` AND the
  Tesseract binary installed separately (not a pip package) - see
  requirements-optional.txt for details.
"""
from __future__ import annotations

import io
import re

from .pdf_loader import Block, RawPage

_HEADER_UNIT_RE = re.compile(r"\(([a-zA-Z%/°]+)\)")
_PURELY_NUMERIC_RE = re.compile(r"^-?\d+(?:\.\d+)?$")


def _rows_with_units_inlined(rows: list[list[str]]) -> list[list[str]]:
    """A table cell showing "300" under a column header "Concentration
    (ppm)" carries no unit once that row is flattened to plain text on its
    own - "IDLH | 300 | ..." - which means nothing downstream (including the
    numeric-claims checker) can tell it's a value in ppm. Repeat the
    column's unit into each purely-numeric data cell so it survives
    flattening, the same way a reader looking at the actual table would
    understand it from the column header."""
    if not rows:
        return rows
    header = rows[0]
    units = [m.group(1) if (m := _HEADER_UNIT_RE.search(h or "")) else None for h in header]
    if not any(units):
        return rows

    new_rows = [header]
    for row in rows[1:]:
        new_row = []
        for cell, unit in zip(row, units):
            if unit and cell and _PURELY_NUMERIC_RE.match(cell.strip()):
                new_row.append(f"{cell.strip()} {unit}")
            else:
                new_row.append(cell)
        new_rows.append(new_row)
    return new_rows


def extract_text_direct(block: Block, page: RawPage) -> str:
    """For a figure/table block from a born-digital PDF, PyMuPDF has already
    given us any real text inside that region (table rows, or any text
    objects overlapping a figure). This just formats it."""
    if block.kind == "table" and block.table_rows:
        rows = _rows_with_units_inlined(block.table_rows)
        text = "\n".join(" | ".join(cell or "" for cell in row) for row in rows)
    else:
        text = block.text
    if block.embedded_text:
        text = (text + "\n" + block.embedded_text).strip()
    return text


def extract_text_tesseract(block: Block, page: RawPage) -> str:
    try:
        import pytesseract
        from PIL import Image
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "Tesseract OCR backend requires `pip install pytesseract pillow` "
            "plus the Tesseract binary (see requirements-optional.txt)."
        ) from e

    if page.image_png_bytes is None:
        raise ValueError("RawPage was loaded without render_images=True; no page image to OCR.")

    img = Image.open(io.BytesIO(page.image_png_bytes))
    # block.bbox is in PDF point coordinates; the rendered image may be at a
    # different zoom, so scale by the ratio of pixel size to PDF page size.
    scale_x = img.width / page.width
    scale_y = img.height / page.height
    x0, y0, x1, y1 = block.bbox
    crop = img.crop((x0 * scale_x, y0 * scale_y, x1 * scale_x, y1 * scale_y))
    return pytesseract.image_to_string(crop).strip()


def extract_text(block: Block, page: RawPage, backend: str = "direct") -> str:
    if backend == "direct":
        return extract_text_direct(block, page)
    if backend == "tesseract":
        return extract_text_tesseract(block, page)
    raise ValueError(f"Unknown OCR backend: {backend!r}")
