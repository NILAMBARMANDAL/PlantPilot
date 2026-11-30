"""Pluggable chat-completion backends for answer generation and the LLM half
of the citation verifier.

- "heuristic" (default, free, offline): an extractive baseline - scores every
  sentence across the retrieved context chunks by token overlap with the
  question and returns the best few, verbatim. This is a real, classic
  extractive-QA technique (not a stub): it always produces a grounded
  answer (since it's literally copied from the source), which is exactly
  why it's a sensible zero-dependency default for a system whose whole
  point is citation-grounded answers.
- "ollama": a real local LLM via an Ollama server (`ollama pull llama3.1`,
  `ollama serve`).
- "gemini": a real call to Google's Gemini API (needs GEMINI_API_KEY).

compare_llms.py (top-level script) uses "ollama" vs "gemini" directly to
measure latency/cost; the agent graph itself uses whichever backend
`config.llm_backend` names, with a safe fallback to "heuristic" on error.
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from typing import Protocol

logger = logging.getLogger(__name__)

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "the", "a", "an", "of", "to", "in", "on", "for", "and", "or", "is", "are", "what",
    "how", "does", "do", "with", "at", "by", "it", "this", "that", "be", "was", "were",
}


def _tokens(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS}


@dataclass
class LLMResponse:
    text: str
    backend_used: str
    latency_seconds: float


class LLMBackend(Protocol):
    name: str

    def answer(self, question: str, context_chunks: list[str]) -> str: ...


class HeuristicBackend:
    name = "heuristic"

    def answer(self, question: str, context_chunks: list[str]) -> str:
        q_tokens = _tokens(question)
        candidates = []
        for chunk in context_chunks:
            for sentence in _SENTENCE_RE.split(chunk):
                sentence = sentence.strip()
                if len(sentence) < 15:
                    continue
                overlap = len(q_tokens & _tokens(sentence))
                if overlap > 0:
                    candidates.append((overlap, sentence))

        if not candidates:
            from .verifier import NO_ANSWER_FOUND_MESSAGE

            return NO_ANSWER_FOUND_MESSAGE

        candidates.sort(key=lambda x: x[0], reverse=True)
        top_sentences = [s for _, s in candidates[:3]]
        return " ".join(top_sentences)


class OllamaBackend:
    name = "ollama"

    def answer(self, question: str, context_chunks: list[str]) -> str:
        import requests

        from ..config import settings

        context = "\n\n".join(f"[Source {i + 1}] {c}" for i, c in enumerate(context_chunks))
        prompt = (
            "Answer the question using ONLY the sources below. Cite sources as [Source N]. "
            "If the sources don't contain the answer, say so.\n\n"
            f"{context}\n\nQuestion: {question}\nAnswer:"
        )
        resp = requests.post(
            f"{settings.ollama_host}/api/generate",
            json={"model": settings.ollama_model, "prompt": prompt, "stream": False},
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()["response"].strip()


class GeminiBackend:
    name = "gemini"

    def answer(self, question: str, context_chunks: list[str]) -> str:
        import google.generativeai as genai

        from ..config import settings

        if not settings.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is not set")

        context = "\n\n".join(f"[Source {i + 1}] {c}" for i, c in enumerate(context_chunks))
        prompt = (
            "Answer the question using ONLY the sources below. Cite sources as [Source N]. "
            "If the sources don't contain the answer, say so.\n\n"
            f"{context}\n\nQuestion: {question}\nAnswer:"
        )
        genai.configure(api_key=settings.gemini_api_key)
        model = genai.GenerativeModel(settings.gemini_model)
        response = model.generate_content(prompt)
        return response.text.strip()


_BACKENDS = {"heuristic": HeuristicBackend, "ollama": OllamaBackend, "gemini": GeminiBackend}


def get_backend(name: str) -> LLMBackend:
    if name not in _BACKENDS:
        raise ValueError(f"Unknown LLM backend: {name!r}. Choose from {list(_BACKENDS)}.")
    return _BACKENDS[name]()


def answer_with_fallback(question: str, context_chunks: list[str], backend_name: str) -> LLMResponse:
    """Try the configured backend; fall back to the heuristic one (and say so
    in backend_used) if it errors - e.g. Ollama not running, no API key."""
    start = time.perf_counter()
    try:
        backend = get_backend(backend_name)
        text = backend.answer(question, context_chunks)
        return LLMResponse(text=text, backend_used=backend.name, latency_seconds=time.perf_counter() - start)
    except Exception as e:
        if backend_name == "heuristic":
            raise
        logger.warning("LLM backend %r failed (%s); falling back to heuristic.", backend_name, e)
        text = HeuristicBackend().answer(question, context_chunks)
        return LLMResponse(
            text=text, backend_used=f"heuristic (fallback from {backend_name})", latency_seconds=time.perf_counter() - start
        )
