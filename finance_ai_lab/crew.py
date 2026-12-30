"""Bounded planner/worker/reviewer workflow and honest single-pass baseline."""
try:
    from typing_extensions import TypedDict
except ImportError:
    from typing import TypedDict
from .data import TOPICS
from .grounded_qa import answer_question, supported
from .retrieval import MemoryIndex

class State(TypedDict):
    requested: list[str]
    plan: list[str]
    evidence: dict[str, dict[str, str]]
    missing: list[str]
    approved: bool
    attempts: int
    max_attempts: int
    calls: list[str]
    simulate_omission: bool

def initial_state(topics: list[str], max_attempts: int = 2, simulate_omission: bool = False) -> State:
    if not 1 <= max_attempts <= 10:
        raise ValueError("max_attempts must be 1–10")
    cleaned = list(dict.fromkeys(t.strip().lower() for t in topics if t.strip()))
    if not cleaned:
        raise ValueError("At least one topic is required")
    return {"requested": cleaned, "plan": [], "evidence": {}, "missing": [],
            "approved": False, "attempts": 0, "max_attempts": max_attempts,
            "calls": [], "simulate_omission": simulate_omission}

def planner(state: State) -> dict:
    return {"plan": list(state["requested"]), "calls": [*state["calls"], "planner"]}

def research(topic: str) -> dict[str, str] | None:
    if topic not in TOPICS:
        return None
    answer, hits = answer_question(TOPICS[topic], MemoryIndex())
    if not answer.abstained and supported(answer, hits):
        claim = answer.claims[0]
        return {"text": claim.text, "citation": claim.citation}
    return None

def worker(state: State) -> dict:
    evidence = dict(state["evidence"])
    needed = [topic for topic in state["plan"] if topic not in evidence]
    # A deliberately injected omission tests the reviewer; default is normal.
    if state["simulate_omission"] and state["attempts"] == 0 and len(needed) > 1:
        needed = needed[:-1]
    for topic in needed:
        result = research(topic)
        if result is not None:
            evidence[topic] = result
    return {"evidence": evidence, "attempts": state["attempts"] + 1,
            "calls": [*state["calls"], "worker"]}

def reviewer(state: State) -> dict:
    chunks = {c.id: c.text for c in MemoryIndex().chunks}
    missing = []
    for topic in state["plan"]:
        item = state["evidence"].get(topic, {})
        citation = item.get("citation", "")
        if not citation.startswith(topic + ":") or chunks.get(citation) != item.get("text"):
            missing.append(topic)
    return {"missing": missing, "approved": not missing,
            "calls": [*state["calls"], "reviewer"]}

def route(state: State) -> str:
    return "finish" if state["approved"] or state["attempts"] >= state["max_attempts"] else "revise"

def run_crew(topics: list[str], max_attempts: int = 2, simulate_omission: bool = False) -> State:
    state = initial_state(topics, max_attempts, simulate_omission)
    state.update(planner(state))
    while True:
        state.update(worker(state))
        state.update(reviewer(state))
        if route(state) == "finish":
            return state

def single_pass(topics: list[str]) -> State:
    """No artificial omission; comparable coverage check after one pass."""
    state = initial_state(topics, max_attempts=1)
    state["plan"] = state["requested"]
    state["evidence"] = {t: item for t in state["plan"] if (item := research(t)) is not None}
    state["attempts"] = 1
    state["calls"] = ["single_pass"]
    state.update(reviewer(state))
    return state

def summarize(state: State) -> dict:
    return {"approved": state["approved"], "attempts": state["attempts"], "node_calls": len(state["calls"]),
            "trace": state["calls"], "coverage": len(set(state["plan"]) - set(state["missing"])) / len(state["plan"]),
            "missing_topics": state["missing"], "evidence": state["evidence"]}

def build_langgraph():
    """Real optional LangGraph StateGraph; same deterministic node functions."""
    from langgraph.graph import StateGraph, START, END
    graph = StateGraph(State)
    graph.add_node("planner", planner)
    graph.add_node("worker", worker)
    graph.add_node("reviewer", reviewer)
    graph.add_edge(START, "planner")
    graph.add_edge("planner", "worker")
    graph.add_edge("worker", "reviewer")
    graph.add_conditional_edges("reviewer", route, {"revise": "worker", "finish": END})
    return graph.compile()
