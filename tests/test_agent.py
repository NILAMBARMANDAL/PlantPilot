import tempfile

from src.plantpilot.agent import calc_tools
from src.plantpilot.agent.graph import run_agent
from src.plantpilot.agent.verifier import verify
from src.plantpilot.ingestion.chunking import chunk_pdf
from src.plantpilot.ingestion.sample_docs import generate_sample_docs
from src.plantpilot.retrieval.index import build_index


def _build_test_index():
    tmp = tempfile.mkdtemp()
    paths = generate_sample_docs(tmp)
    all_chunks = []
    for p in paths:
        all_chunks.extend(chunk_pdf(p))
    return build_index(all_chunks, prefer_sentence_transformers=False)


def test_exposure_margin_calculation():
    result = calc_tools.exposure_margin(210, 300)
    assert result.margin_absolute == 90
    assert result.margin_pct == 30.0
    assert result.exceeds_threshold is False


def test_exposure_margin_exceeds():
    result = calc_tools.exposure_margin(350, 300)
    assert result.exceeds_threshold is True


def test_pressure_conversion_round_trip():
    bar_value = 10.0
    psi_value = calc_tools.convert_pressure(bar_value, "bar", "psi")
    back_to_bar = calc_tools.convert_pressure(psi_value, "psi", "bar")
    assert abs(back_to_bar - bar_value) < 1e-6


def test_verifier_supports_grounded_answer():
    context = ["The IDLH threshold for ammonia is 300 ppm, per the safety data sheet."]
    result = verify("The IDLH threshold for ammonia is 300 ppm.", context)
    assert result.verdict == "supported"


def test_verifier_refuses_ungrounded_answer():
    context = ["The IDLH threshold for ammonia is 300 ppm, per the safety data sheet."]
    result = verify("The recommended marinade time for salmon is 30 minutes.", context)
    assert result.verdict == "refused"


def test_agent_retrieval_route_end_to_end():
    index = _build_test_index()
    state = run_agent(index, "What is the IDLH threshold for ammonia?")
    assert state["route"] == "retrieval"
    assert state["verdict"] in ("supported", "unsupported")
    assert len(state["citations"]) > 0


def test_agent_calculation_route_end_to_end():
    index = _build_test_index()
    state = run_agent(index, "We are reading 210 ppm, what is the margin to the 300 ppm threshold?")
    assert state["route"] == "calculation"
    assert state["calc_result"]["tool"] == "exposure_margin"


def test_agent_refuses_out_of_scope_question():
    index = _build_test_index()
    state = run_agent(index, "What is the recommended marinade time for grilled salmon?")
    assert state["verdict"] == "refused"
