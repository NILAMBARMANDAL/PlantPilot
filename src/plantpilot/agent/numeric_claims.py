"""Extracts and cross-checks numerical claims (value + unit + what it's a
value *of*) so the verifier can tell "this number is literally present
somewhere in the sources" apart from "this number is the value the sources
actually give for this specific thing".

This is deliberately domain-general: it looks for NUMBER + UNIT patterns and
uses the surrounding words as a generic "subject" signature, rather than
hardcoding any particular threshold name (IDLH, TWA, ...) or chemical. It
will work the same way for a pressure limit, a time duration, or a
percentage in a completely different document set.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..retrieval.index import tokenize

_STOPWORDS = {
    "the", "a", "an", "of", "to", "in", "on", "for", "and", "or", "is", "are", "what", "how",
    "does", "do", "with", "at", "by", "it", "this", "that", "be", "was", "were", "per", "as",
    "above", "below", "than", "exceed", "exceeds", "exceeding",
}

# A number immediately followed (within a couple of chars) by a recognised
# unit token. Extend this list as new document types/units show up - it's
# just a lexicon, not logic specific to any one document.
_UNITS = [
    "ppm", "mg/l", "mg/m3", "psi", "bar", "kpa", "mpa", "%", "percent",
    "degc", "°c", "degf", "°f", "min", "minutes", "hr", "hours", "days",
]
_UNIT_PATTERN = "|".join(re.escape(u) for u in sorted(_UNITS, key=len, reverse=True))
_NUMERIC_CLAIM_RE = re.compile(rf"(\d+(?:\.\d+)?)\s*({_UNIT_PATTERN})\b", re.IGNORECASE)

_SENTENCE_RE = re.compile(r"(?<=[.!?;])\s+")


def _normalize_unit(unit: str) -> str:
    u = unit.lower()
    return {"percent": "%", "degc": "°c", "degf": "°f", "hours": "hr", "minutes": "min"}.get(u, u)


@dataclass
class NumericalClaim:
    value: float
    unit: str
    subject_tokens: frozenset[str]  # content words describing what the number is a value OF
    snippet: str
    chunk_id: str | None = None
    doc_id: str | None = None


_WORD_RE = re.compile(r"[A-Za-z0-9/.%°-]+")


def extract_numeric_claims(
    text: str, chunk_id: str | None = None, doc_id: str | None = None, window: int = 6, line_scoped: bool = False
) -> list[NumericalClaim]:
    """For each number+unit found, the "subject" is the nearby words that
    describe what the number is a value OF.

    Two different splitting strategies, because prose and tables carry their
    "what is this a number of" signal differently:

    - Free-running prose (`line_scoped=False`, the default): a single
      sentence can legitimately state two different numbers for two
      different things ("above 300 ppm is IDLH; above 5000 ppm is rapidly
      fatal") - and a border-dumb line split would also wrongly merge the
      next table row into the window if the chunk mixes prose and a table.
      So: split into sentences, then take a small word-window around each
      specific number *within its sentence* as the subject - not the whole
      sentence, and never crossing into another sentence/row.
    - A table flattened to one "row per line" (`line_scoped=True`, pass this
      for chunks whose `kind == "table"`): each line already *is* one
      self-contained row (e.g. "IDLH | 300 ppm | Emergency shutdown..."), so
      the subject is that whole row - critically, NOT a word-window that
      could bleed into the next row above/below. Windowing here would wrongly
      cluster together several genuinely different rows (TWA, STEL, IDLH, ...)
      as if they were conflicting values for "the same" threshold.
    """
    if line_scoped:
        units_of_text = [line for line in text.splitlines() if line.strip()]
    else:
        units_of_text = list(_SENTENCE_RE.split(text)) or [text]

    claims = []
    for unit_text in units_of_text:
        words = list(_WORD_RE.finditer(unit_text))
        for match in _NUMERIC_CLAIM_RE.finditer(unit_text):
            value = float(match.group(1))
            unit = _normalize_unit(match.group(2))

            if line_scoped:
                nearby_text = unit_text  # the whole row - rows are already short and self-contained
            else:
                match_word_idx = next((i for i, w in enumerate(words) if w.start() >= match.start()), len(words) - 1)
                lo, hi = max(0, match_word_idx - window), min(len(words), match_word_idx + window + 1)
                nearby_text = " ".join(w.group() for w in words[lo:hi])

            # NOTE: digits are deliberately kept in the subject - "Level 1"
            # vs "Level 2" or "Tier 1" vs "Tier 2" differ ONLY by a digit, and
            # stripping digits would erase exactly the signal that tells two
            # distinctly-labelled items apart.
            subject = {t for t in tokenize(nearby_text) if t not in _STOPWORDS}
            claims.append(
                NumericalClaim(
                    value=value, unit=unit, subject_tokens=frozenset(subject), snippet=unit_text.strip(), chunk_id=chunk_id, doc_id=doc_id
                )
            )
    return claims


def _subject_similarity(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


@dataclass
class ClaimCluster:
    unit: str
    subject_tokens: frozenset[str]  # representative (first claim's) subject
    claims: list[NumericalClaim] = field(default_factory=list)

    @property
    def distinct_values(self) -> list[float]:
        seen = []
        for c in self.claims:
            if not any(abs(c.value - v) / max(abs(v), 1e-9) < 0.01 for v in seen):
                seen.append(c.value)
        return seen

    @property
    def is_conflicting(self) -> bool:
        """More than one distinct value is only a genuine contradiction if
        it comes from more than one source chunk. A single passage
        legitimately enumerating several distinctly-labelled items (e.g. a
        table's rows, or "Level 1 is 50 ppm; Level 2 is 150 ppm") has
        multiple different numbers by design - that's not a conflict. Two
        *different* retrieved chunks giving different numbers for what looks
        like the same thing is the actual failure mode this guards against.
        """
        if len(self.distinct_values) <= 1:
            return False
        chunk_ids = {c.chunk_id for c in self.claims}
        return len(chunk_ids) > 1


def cluster_claims(claims: list[NumericalClaim], similarity_threshold: float = 0.2) -> list[ClaimCluster]:
    """Greedily group claims that are about the same unit and share enough
    subject vocabulary to plausibly be the same real-world quantity."""
    clusters: list[ClaimCluster] = []
    for claim in claims:
        best_cluster, best_score = None, 0.0
        for cluster in clusters:
            if cluster.unit != claim.unit:
                continue
            score = _subject_similarity(cluster.subject_tokens, claim.subject_tokens)
            if score > best_score:
                best_cluster, best_score = cluster, score
        if best_cluster is not None and best_score >= similarity_threshold:
            best_cluster.claims.append(claim)
        else:
            clusters.append(ClaimCluster(unit=claim.unit, subject_tokens=claim.subject_tokens, claims=[claim]))
    return clusters


def find_conflicts(context_claims: list[NumericalClaim], similarity_threshold: float = 0.2) -> list[ClaimCluster]:
    """Clusters of context claims that assert >1 distinct value for what
    looks like the same quantity - i.e. the sources disagree with each
    other, independent of anything the answer says."""
    clusters = cluster_claims(context_claims, similarity_threshold)
    return [c for c in clusters if c.is_conflicting]


def match_claim_to_cluster(claim: NumericalClaim, clusters: list[ClaimCluster], similarity_threshold: float = 0.2) -> ClaimCluster | None:
    best_cluster, best_score = None, 0.0
    for cluster in clusters:
        if cluster.unit != claim.unit:
            continue
        score = _subject_similarity(cluster.subject_tokens, claim.subject_tokens)
        if score > best_score:
            best_cluster, best_score = cluster, score
    return best_cluster if best_score >= similarity_threshold else None
