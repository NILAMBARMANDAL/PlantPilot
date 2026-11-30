"""Pluggable vision-language captioning for table/figure crops.

- "heuristic" (default, free, offline): describes the region from its own
  embedded text and structure - no model call. For a table this is just a
  factual shape description; for a figure it's whatever text PyMuPDF found
  drawn inside that region (see pdf_loader.Block.embedded_text), which for a
  born-digital document is usually the actual labels on the diagram.
- "ollama": real VLM call to a local Ollama server running a vision model
  (e.g. `ollama pull llava`), sending the cropped page image.
- "gemini": real VLM call to Google Gemini's vision API, sending the cropped
  page image. Needs GEMINI_API_KEY.

Both real backends fall back to the heuristic captioner on any error (e.g.
Ollama not running, no API key set) so the pipeline never hard-fails on a
missing optional service - it just runs with a weaker caption and a logged
warning.
"""
from __future__ import annotations

import base64
import io
import logging

from .pdf_loader import Block, RawPage

logger = logging.getLogger(__name__)


def _crop_page_image(block: Block, page: RawPage) -> bytes | None:
    if page.image_png_bytes is None:
        return None
    try:
        from PIL import Image
    except ImportError:
        return None

    img = Image.open(io.BytesIO(page.image_png_bytes))
    scale_x = img.width / page.width
    scale_y = img.height / page.height
    x0, y0, x1, y1 = block.bbox
    pad = 4
    box = (
        max(0, x0 * scale_x - pad),
        max(0, y0 * scale_y - pad),
        min(img.width, x1 * scale_x + pad),
        min(img.height, y1 * scale_y + pad),
    )
    crop = img.crop(box)
    buf = io.BytesIO()
    crop.save(buf, format="PNG")
    return buf.getvalue()


def caption_table(block: Block, page: RawPage, backend: str = "heuristic") -> str:
    n_rows = len(block.table_rows) if block.table_rows else 0
    n_cols = len(block.table_rows[0]) if block.table_rows else 0
    header = block.table_rows[0] if block.table_rows else []
    base_caption = f"Table with {max(n_rows - 1, 0)} data rows and {n_cols} columns (columns: {', '.join(header)})."

    if backend == "heuristic":
        return base_caption
    try:
        return _vlm_caption_image(block, page, backend, context_hint=base_caption)
    except Exception as e:  # pragma: no cover - depends on an external service
        logger.warning("VLM captioning backend %r failed (%s); falling back to heuristic caption.", backend, e)
        return base_caption


def caption_figure(block: Block, page: RawPage, backend: str = "heuristic") -> str:
    if block.embedded_text:
        base_caption = f"Figure containing the labels: {block.embedded_text.replace(chr(10), '; ')}."
    else:
        base_caption = "Figure (no embedded text labels detected)."

    if backend == "heuristic":
        return base_caption
    try:
        return _vlm_caption_image(block, page, backend, context_hint=base_caption)
    except Exception as e:  # pragma: no cover - depends on an external service
        logger.warning("VLM captioning backend %r failed (%s); falling back to heuristic caption.", backend, e)
        return base_caption


def _vlm_caption_image(block: Block, page: RawPage, backend: str, context_hint: str) -> str:
    image_bytes = _crop_page_image(block, page)
    if image_bytes is None:
        raise RuntimeError("No page image available to send to the VLM (render_images=False?)")

    prompt = (
        "Describe this figure/table from a process-safety document in one or two factual sentences, "
        f"suitable for a search index. Context: {context_hint}"
    )

    if backend == "ollama":
        return _caption_via_ollama(image_bytes, prompt)
    if backend == "gemini":
        return _caption_via_gemini(image_bytes, prompt)
    raise ValueError(f"Unknown VLM backend: {backend!r}")


def _caption_via_ollama(image_bytes: bytes, prompt: str) -> str:
    import requests

    from ..config import settings

    resp = requests.post(
        f"{settings.ollama_host}/api/generate",
        json={
            "model": settings.ollama_vision_model,
            "prompt": prompt,
            "images": [base64.b64encode(image_bytes).decode()],
            "stream": False,
        },
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["response"].strip()


def _caption_via_gemini(image_bytes: bytes, prompt: str) -> str:
    import google.generativeai as genai

    from ..config import settings

    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is not set")

    genai.configure(api_key=settings.gemini_api_key)
    model = genai.GenerativeModel(settings.gemini_model)
    response = model.generate_content([prompt, {"mime_type": "image/png", "data": image_bytes}])
    return response.text.strip()
