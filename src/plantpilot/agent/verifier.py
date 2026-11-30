"""Citation / grounding verifier.

Checks two different things, because they catch different failure modes:

1. Lexical grounding (original check): does each answer sentence actually
   appear, in substance, somewhere in the retrieved context? Catches
   fabricated content with no source at all.

2. Numerical claim consistency (this module's main addition): for each
   number the answer states, does its *specific* supporting source actually
   give that number for that *specific* thing - and do the sources agree
   with each other? Lexical grounding alone cannot catch this: a sentence
   like "exposure above 5000 ppm is IDLH" can be 100% lexically grounded
   (it's copied verbatim from one chunk) while being factually wrong,
   because a *different* chunk's table says IDLH is 300 ppm. Both chunks
   were individually "present in the sources" - the problem is specifically
   that they disagree about one number, which a per-sentence grounding
   check can't see without actually comparing the numbers.

When sources disagree, the verifier does not pick a side: it returns a
"conflict" verdict and rewrites the answer to say so explicitly, citing
which source said what.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..retrieval.index import tokenize
from .numeric_claims import ClaimCluster, NumericalClaim, cluster_claims, extract_numeric_claims, match_claim_to_cluster

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_STOPWORDS = {
    "the", "a", "an", "of", "to", "in", "on", "for", "and", "or", "is", "are", "what", "how",
    "does", "do", "with", "at", "by", "it", "this", "that", "be", "was", "were", "per", "as",
}


def _content_tokens(text: str) -> set[str]:
    return {t for t in tokenize(text) if t not in _STOPWORDS}


REFUSAL_MESSAGE = (
    "I don't have enough support in the retrieved documents to answer this confidently. "
    "Please rephrase the question or check the source documents directly."
)
NO_ANSWER_FOUND_MESSAGE = "I could not find supporting information for this question in the retrieved documents."


@dataclass
class SentenceVerdict:
    sentence: str
    best_overlap: float
    best_source_idx: int | None
    supported: bool


@dataclass
class NumericFinding:
    claim: NumericalClaim
    status: str  # "consistent" | "mismatch" | "conflict"
    cluster: ClaimCluster | None


@dataclass
class VerificationResult:
    verdict: str  # "supported" | "unsupported" | "refused" | "conflict"
    final_answer: str
    sentence_verdicts: list[SentenceVerdict] = field(default_factory=list)
    supported_fraction: float = 0.0
    numeric_findings: list[NumericFinding] = field(default_factory=list)


def _overlap(a_tokens: set[str], b_tokens: set[str]) -> float:
    if not a_tokens:
        return 0.0
    return len(a_tokens & b_tokens) / len(a_tokens)


def _describe_source(claim: NumericalClaim) -> str:
    loc = claim.doc_id or "an unidentified source"
    return f"{loc} states {claim.value:g} {claim.unit} (\"{claim.snippet.strip()}\")"


def _format_conflict_message(question_context: str, cluster: ClaimCluster) -> str:
    by_value: dict[float, list[NumericalClaim]] = {}
    for c in cluster.claims:
        by_value.setdefault(round(c.value, 6), []).append(c)
    lines = [_describe_source(claims[0]) for claims in by_value.values()]
    return (
        "The retrieved sources disagree and I won't guess which is right: "
        + "; ".join(lines)
        + ". Please check the current revision of the source document(s) before relying on this value."
    )


def _check_numeric_claims(answer: str, context_claims: list[NumericalClaim]) -> list[NumericFinding]:
    answer_claims = extract_numeric_claims(answer)
    if not answer_claims:
        return []

    all_clusters = cluster_claims(context_claims)
    findings = []
    for claim in answer_claims:
        cluster = match_claim_to_cluster(claim, all_clusters)
        if cluster is None:
            continue  # no comparable source claim found; lexical check still applies to the sentence
        if cluster.is_conflicting:
            findings.append(NumericFinding(claim=claim, status="conflict", cluster=cluster))
        elif any(abs(claim.value - v) / max(abs(v), 1e-9) < 0.01 for v in cluster.distinct_values):
            findings.append(NumericFinding(claim=claim, status="consistent", cluster=cluster))
        else:
            findings.append(NumericFinding(claim=claim, status="mismatch", cluster=cluster))
    return findings


def verify(
    answer: str,
    context_chunks: list[str],
    context_meta: list[dict] | None = None,
    min_overlap: float = 0.25,
    max_unsupported_fraction: float = 0.5,
) -> VerificationResult:
    if not answer.strip():
        return VerificationResult("refused", REFUSAL_MESSAGE)
    if answer.strip() == NO_ANSWER_FOUND_MESSAGE:
        # The generator itself already said "no answer in context" - that's a
        # refusal already, not a claim to grade for grounding (grading it
        # would just check whether words like "documents" happen to overlap
        # with the retrieved text, which is meaningless here).
        return VerificationResult("refused", answer)

    sentences = [s.strip() for s in _SENTENCE_RE.split(answer) if s.strip()]
    if not sentences:
        return VerificationResult("refused", REFUSAL_MESSAGE)

    chunk_token_sets = [_content_tokens(c) for c in context_chunks]

    verdicts = []
    for sentence in sentences:
        s_tokens = _content_tokens(sentence)
        best_idx, best_score = None, 0.0
        for i, c_tokens in enumerate(chunk_token_sets):
            score = _overlap(s_tokens, c_tokens)
            if score > best_score:
                best_idx, best_score = i, score
        verdicts.append(
            SentenceVerdict(sentence=sentence, best_overlap=best_score, best_source_idx=best_idx, supported=best_score >= min_overlap)
        )

    supported_fraction = sum(v.supported for v in verdicts) / len(verdicts)

    # --- numeric cross-check: can only make the verdict worse, never better ---
    context_claims = []
    for i, chunk_text in enumerate(context_chunks):
        meta = context_meta[i] if context_meta else {}
        context_claims.extend(
            extract_numeric_claims(
                chunk_text, chunk_id=meta.get("chunk_id"), doc_id=meta.get("doc_id"), line_scoped=(meta.get("kind") == "table")
            )
        )
    numeric_findings = _check_numeric_claims(answer, context_claims)

    conflicts = [f for f in numeric_findings if f.status == "conflict"]
    if conflicts:
        message = " ".join(_format_conflict_message(answer, f.cluster) for f in conflicts)
        return VerificationResult("conflict", message, verdicts, supported_fraction, numeric_findings)

    mismatches = [f for f in numeric_findings if f.status == "mismatch"]
    if mismatches:
        caveat = "; ".join(
            f"claimed {f.claim.value:g} {f.claim.unit} but the matching source says "
            f"{', '.join(f'{v:g} {f.claim.unit}' for v in f.cluster.distinct_values)}"
            for f in mismatches
        )
        final = answer + f"\n\n(Note: this answer's numbers don't match the retrieved sources - {caveat}.)"
        return VerificationResult("unsupported", final, verdicts, supported_fraction, numeric_findings)

    if supported_fraction < (1 - max_unsupported_fraction):
        return VerificationResult("refused", REFUSAL_MESSAGE, verdicts, supported_fraction, numeric_findings)

    if supported_fraction < 1.0:
        caveat_sentences = [v.sentence for v in verdicts if not v.supported]
        final = answer + f"\n\n(Note: {len(caveat_sentences)} statement(s) above could not be fully verified against the retrieved sources.)"
        return VerificationResult("unsupported", final, verdicts, supported_fraction, numeric_findings)

    return VerificationResult("supported", answer, verdicts, supported_fraction, numeric_findings)
