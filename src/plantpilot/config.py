"""Central configuration, loaded from environment variables / a .env file.

Nothing here is required to run the system end-to-end: every setting has a
default that makes the pipeline work fully offline with no API keys, using
the heuristic fallbacks documented in each module. Set the corresponding
env vars (see .env.example) to opt into the real optional backends.
"""
from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="PLANTPILOT_", env_file=str(REPO_ROOT / ".env"), env_file_encoding="utf-8", extra="ignore"
    )

    # --- directories ---
    sample_docs_dir: Path = REPO_ROOT / "data" / "sample_docs"
    index_dir: Path = REPO_ROOT / "data" / "index"
    eval_dir: Path = REPO_ROOT / "data" / "eval"

    # --- retrieval ---
    chunk_max_chars: int = 800
    chunk_overlap_chars: int = 120
    retrieval_top_k: int = 20
    rerank_top_k: int = 5
    bm25_weight: float = 0.5  # vs. dense weight (1 - bm25_weight), in hybrid fusion

    # --- layout detection ---
    # "yolo" uses ultralytics (needs `pip install -r requirements-optional.txt`
    # and downloads pretrained weights on first use); "heuristic" needs nothing
    # extra and runs on PyMuPDF's own text/image block geometry.
    layout_backend: str = Field(default="heuristic")

    # --- OCR ---
    # "tesseract" needs pytesseract + the Tesseract binary installed; "direct"
    # just reads the embedded PDF text (correct and free for born-digital PDFs
    # like the generated sample docs - real scanned documents would need
    # "tesseract").
    ocr_backend: str = Field(default="direct")

    # --- vision-language captioning for tables/figures ---
    # "ollama" (local, needs an Ollama server running a vision model, e.g.
    # `ollama pull llava`), "gemini" (needs GEMINI_API_KEY), or "heuristic"
    # (free, offline, describes the crop from its OCR'd text + layout only).
    vlm_backend: str = Field(default="heuristic")

    # --- LLM backends for the agent's generation + verification steps ---
    llm_backend: str = Field(default="heuristic")  # "ollama" | "gemini" | "heuristic"
    ollama_host: str = Field(default="http://localhost:11434")
    ollama_model: str = Field(default="llama3.1")
    ollama_vision_model: str = Field(default="llava")
    gemini_api_key: str | None = Field(default=None)
    gemini_model: str = Field(default="gemini-1.5-flash")


settings = Settings()
