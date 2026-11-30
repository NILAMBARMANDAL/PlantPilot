"""The LangGraph agent: router -> {retrieve -> rerank -> generate -> verify}
                                  {calculate}
                         -> END

The router sends arithmetic questions (exposure margins, unit conversions,
relief-valve overpressure checks) straight to the calculation tools instead
of the RAG path; everything else goes through hybrid retrieval, reranking,
answer generation, and the citation verifier.
"""
from __future__ import annotations

import re
from typing import Literal, TypedDict

from langgraph.graph import END, StateGraph

from ..retrieval.hybrid import SearchResult, hybrid_search
from ..retrieval.index import HybridIndex
from ..retrieval.reranker import rerank
from . import calc_tools
from .llm_backends import answer_with_fallback
from .verifier import VerificationResult, verify

_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
_PRESSURE_UNITS = {"bar", "psi", "kpa", "mpa"}


class Citation(TypedDict):
    chunk_id: str
    doc_id: str
    page: int
    kind: str


class AgentState(TypedDict, total=False):
    question: str
    route: Literal["retrieval", "calculation"]
    retrieved: list[SearchResult]
    reranked: list[SearchResult]
    context_chunks: list[str]
    citations: list[Citation]
    raw_answer: str
    llm_backend_used: str
    answer: str
    verdict: str
    supported_fraction: float
    calc_result: dict | None


def _extract_numbers(question: str) -> list[float]:
    return [float(x) for x in _NUMBER_RE.findall(question)]


def route_node(state: AgentState) -> AgentState:
    q = state["question"].lower()
    numbers = _extract_numbers(q)
    # "convert" only needs one number (the value to convert); the other
    # calc tools compare two values (a reading vs. a threshold, or a set
    # pressure vs. a design pressure), so they need two.
    is_arithmetic_question = ("convert" in q and len(numbers) >= 1) or (
        len(numbers) >= 2 and any(kw in q for kw in ["margin", "exceed", "overpressure", "relief", "how far", "within limit"])
    )
    state["route"] = "calculation" if is_arithmetic_question else "retrieval"
    return state


def calculate_node(state: AgentState) -> AgentState:
    q = state["question"].lower()
    numbers = _extract_numbers(q)
    result = None
    try:
        if "convert" in q:
            from_unit = next((u for u in _PRESSURE_UNITS if u in q.split("to")[0]), None)
            to_unit = next((u for u in _PRESSURE_UNITS if u in q.split("to")[-1]), None)
            if from_unit and to_unit and numbers:
                converted = calc_tools.convert_pressure(numbers[0], from_unit, to_unit)
                result = {"tool": "convert_pressure", "input": numbers[0], "from": from_unit, "to": to_unit, "result": converted}
        elif "relief" in q or "overpressure" in q:
            check = calc_tools.relief_valve_overpressure_check(numbers[0], numbers[1])
            result = {"tool": "relief_valve_overpressure_check", **check}
        elif numbers:
            margin = calc_tools.exposure_margin(numbers[0], numbers[1])
            result = {"tool": "exposure_margin", **vars(margin)}
    except (IndexError, ValueError) as e:
        result = {"error": str(e)}

    state["calc_result"] = result
    if result and "error" not in result:
        state["answer"] = f"Calculation result ({result['tool']}): {result}"
        state["verdict"] = "calculated"
        state["supported_fraction"] = 1.0
    else:
        state["answer"] = "I detected a calculation question but couldn't parse the required numbers confidently."
        state["verdict"] = "refused"
        state["supported_fraction"] = 0.0
    state["context_chunks"] = []
    state["citations"] = []
    return state


def make_retrieve_node(index: HybridIndex, top_k: int):
    def retrieve_node(state: AgentState) -> AgentState:
        state["retrieved"] = hybrid_search(index, state["question"], top_k=top_k)
        return state

    return retrieve_node


def make_rerank_node(rerank_top_k: int):
    def rerank_node(state: AgentState) -> AgentState:
        reranked = rerank(state["question"], state["retrieved"], top_k=rerank_top_k)
        state["reranked"] = reranked
        state["context_chunks"] = [r.chunk.text for r in reranked]
        state["citations"] = [
            {"chunk_id": r.chunk.chunk_id, "doc_id": r.chunk.doc_id, "page": r.chunk.page, "kind": r.chunk.kind}
            for r in reranked
        ]
        return state

    return rerank_node


def make_generate_node(llm_backend: str):
    def generate_node(state: AgentState) -> AgentState:
        response = answer_with_fallback(state["question"], state["context_chunks"], llm_backend)
        state["raw_answer"] = response.text
        state["llm_backend_used"] = response.backend_used
        return state

    return generate_node


def verify_node(state: AgentState) -> AgentState:
    result: VerificationResult = verify(state["raw_answer"], state["context_chunks"], context_meta=state.get("citations"))
    state["answer"] = result.final_answer
    state["verdict"] = result.verdict
    state["supported_fraction"] = result.supported_fraction
    return state


def _route_decision(state: AgentState) -> str:
    return state["route"]


def build_graph(index: HybridIndex, llm_backend: str = "heuristic", retrieval_top_k: int = 20, rerank_top_k: int = 5):
    graph = StateGraph(AgentState)
    graph.add_node("router", route_node)
    graph.add_node("calculate", calculate_node)
    graph.add_node("retrieve", make_retrieve_node(index, retrieval_top_k))
    graph.add_node("rerank", make_rerank_node(rerank_top_k))
    graph.add_node("generate", make_generate_node(llm_backend))
    graph.add_node("verify", verify_node)

    graph.set_entry_point("router")
    graph.add_conditional_edges("router", _route_decision, {"calculation": "calculate", "retrieval": "retrieve"})
    graph.add_edge("calculate", END)
    graph.add_edge("retrieve", "rerank")
    graph.add_edge("rerank", "generate")
    graph.add_edge("generate", "verify")
    graph.add_edge("verify", END)

    return graph.compile()


def run_agent(index: HybridIndex, question: str, llm_backend: str = "heuristic", retrieval_top_k: int = 20, rerank_top_k: int = 5) -> AgentState:
    app = build_graph(index, llm_backend=llm_backend, retrieval_top_k=retrieval_top_k, rerank_top_k=rerank_top_k)
    return app.invoke({"question": question})
