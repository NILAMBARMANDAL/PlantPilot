"""Regression tests for the numeric-claim cross-checking in the verifier.

These use deliberately synthetic, domain-generic fixture text (not the
ammonia/IDLH example that originally surfaced the bug) so the tests exercise
the *general* mechanism - contradictory safety thresholds, contradictory
units, table-vs-prose conflicts - rather than hardcoding one specific fact.
"""
from __future__ import annotations

from src.plantpilot.agent.numeric_claims import cluster_claims, extract_numeric_claims, find_conflicts
from src.plantpilot.agent.verifier import verify


def test_extract_numeric_claims_finds_value_and_unit():
    claims = extract_numeric_claims("The maximum allowable pressure is 150 psi for this vessel.")
    assert len(claims) == 1
    assert claims[0].value == 150.0
    assert claims[0].unit == "psi"


def test_two_different_thresholds_in_one_sentence_are_not_confused():
    """A single sentence naming two different things with two different
    numbers must NOT be treated as one thing with two conflicting values."""
    text = "Alarm Level 1 is set at 50 ppm; Alarm Level 2 is set at 150 ppm."
    claims = extract_numeric_claims(text)
    clusters = cluster_claims(claims)
    assert all(not c.is_conflicting for c in clusters), "different thresholds wrongly merged into one conflicting cluster"


def test_table_rows_are_each_their_own_subject_not_one_big_cluster():
    """A legitimate table with five different named thresholds (five
    different, correct, non-conflicting values) must not be flagged as one
    cluster with five conflicting values."""
    table_text = (
        "Threshold | Concentration (ppm) | Required Action\n"
        "Level A | 25 ppm | Routine monitoring\n"
        "Level B | 35 ppm | Supervisor notification\n"
        "Level C | 50 ppm | Evacuate non-essential personnel\n"
        "Level D | 150 ppm | Full area evacuation\n"
        "Level E | 300 ppm | Emergency shutdown\n"
    )
    claims = extract_numeric_claims(table_text, line_scoped=True)
    assert len(claims) == 5
    conflicts = find_conflicts(claims)
    assert conflicts == [], f"a legitimate multi-row table was wrongly flagged as conflicting: {conflicts}"


def test_same_threshold_different_value_across_chunks_is_a_real_conflict():
    """Two different source chunks genuinely disagreeing about the SAME
    named threshold and unit must be detected as a conflict."""
    chunk_a = "Per the safety procedure, the maximum exposure limit (MEL) is 300 ppm."
    chunk_b = "Table 1 - Exposure Limits\nMEL | 500 ppm | Emergency response required\n"
    claims = extract_numeric_claims(chunk_a, chunk_id="c1", doc_id="doc_a") + extract_numeric_claims(
        chunk_b, chunk_id="c2", doc_id="doc_b", line_scoped=True
    )
    conflicts = find_conflicts(claims)
    assert len(conflicts) == 1
    assert sorted(conflicts[0].distinct_values) == [300.0, 500.0]


def test_verifier_flags_conflict_when_answer_cites_one_side_of_disagreeing_sources():
    """This is the exact shape of the originally reported bug: the answer
    confidently states one number, and is 100% lexically grounded (it's
    copied verbatim from a real chunk) - but a *different* retrieved chunk
    gives a different number for what is recognisably the same threshold.
    The verifier must not say "supported" here.
    """
    answer = "The maximum exposure limit (MEL) is 500 ppm."
    context_chunks = [
        "Per the safety procedure, the maximum exposure limit (MEL) is 300 ppm.",
        "Table 1 - Exposure Limits\nMEL | 500 ppm | Emergency response required\n",
    ]
    context_meta = [
        {"chunk_id": "c1", "doc_id": "doc_a", "kind": "text"},
        {"chunk_id": "c2", "doc_id": "doc_b", "kind": "table"},
    ]
    result = verify(answer, context_chunks, context_meta=context_meta)
    assert result.verdict == "conflict"
    assert "300" in result.final_answer and "500" in result.final_answer
    assert "doc_a" in result.final_answer and "doc_b" in result.final_answer


def test_verifier_flags_mismatch_when_answer_number_matches_neither_source():
    answer = "The maximum exposure limit (MEL) is 999 ppm."
    context_chunks = ["Per the safety procedure, the maximum exposure limit (MEL) is 300 ppm."]
    context_meta = [{"chunk_id": "c1", "doc_id": "doc_a", "kind": "text"}]
    result = verify(answer, context_chunks, context_meta=context_meta)
    assert result.verdict == "unsupported"
    assert "999" in result.final_answer


def test_verifier_passes_consistent_numeric_claim():
    answer = "The maximum exposure limit (MEL) is 300 ppm."
    context_chunks = [
        "Per the safety procedure, the maximum exposure limit (MEL) is 300 ppm.",
        "Table 1 - Exposure Limits\nMEL | 300 ppm | Emergency response required\n",
    ]
    context_meta = [
        {"chunk_id": "c1", "doc_id": "doc_a", "kind": "text"},
        {"chunk_id": "c2", "doc_id": "doc_a", "kind": "table"},
    ]
    result = verify(answer, context_chunks, context_meta=context_meta)
    assert result.verdict == "supported"


def test_verifier_does_not_falsely_conflict_on_different_units():
    """150 psi and 150 bar are not the same claim just because the number
    matches - different units must not be merged into one cluster."""
    answer = "The relief set pressure is 150 psi."
    context_chunks = [
        "The relief set pressure is 150 psi.",
        "A separate system elsewhere operates at 150 bar.",
    ]
    context_meta = [
        {"chunk_id": "c1", "doc_id": "doc_a", "kind": "text"},
        {"chunk_id": "c2", "doc_id": "doc_b", "kind": "text"},
    ]
    result = verify(answer, context_chunks, context_meta=context_meta)
    assert result.verdict == "supported"
