"""Graph wiring: every node, edge and routing decision in one file.

Why: nodes stay plain functions; all routing (clarify loop, stop, broaden loop) is declared
here so control flow can be read in one place. Route functions are pure and read only state,
so each is unit-tested without running a graph.

Built so far: intake -> clarify loop -> plan -> approve_plan -> fetch -> broaden loop.
The "analyse" route ends the run until the analysis nodes (analyse_batch, merge,
compute_metrics, write_brief, render) are added.
"""

from __future__ import annotations

from typing import Any, Literal

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore
from langgraph.types import Checkpointer
from pydantic import BaseModel

from scout import schemas
from scout.nodes.approve_plan import approve_plan
from scout.nodes.broaden import broaden, should_broaden
from scout.nodes.clarify import clarify
from scout.nodes.fetch import fetch
from scout.nodes.intake import intake, is_searchable
from scout.nodes.plan import plan
from scout.nodes.stop import stop
from scout.state import ScoutState

AfterIntake = Literal["clarify", "plan", "stop"]
AfterFetch = Literal["broaden", "analyse"]


def route_after_intake(state: ScoutState) -> AfterIntake:
    """Ask while intake has questions; plan once the request is searchable; otherwise stop."""
    if state.get("pending_questions"):
        return "clarify"
    request = state.get("request")
    return "plan" if request is not None and is_searchable(request) else "stop"


def route_after_fetch(state: ScoutState) -> AfterFetch:
    """Broaden while too few relevant postings and a broadening step is left; else analyse."""
    relevant = state.get("relevant_count", 0)
    attempts = state.get("broaden_attempts", 0)
    return "broaden" if should_broaden(relevant, attempts, state["plan"]) else "analyse"


def checkpoint_serializer() -> JsonPlusSerializer:
    """A serializer that may restore exactly our state models from a checkpoint.

    Why: LangGraph is moving to block unregistered types on restore (it warns today), and an
    explicit allowlist means a checkpoint can never instantiate an arbitrary class.
    """
    models = [
        obj
        for obj in vars(schemas).values()
        if isinstance(obj, type)
        and issubclass(obj, BaseModel)
        and obj.__module__ == schemas.__name__
    ]
    return JsonPlusSerializer(allowed_msgpack_modules=models)


def memory_checkpointer() -> InMemorySaver:
    """In-process checkpoints for the CLI and tests; pauses survive within one process."""
    return InMemorySaver(serde=checkpoint_serializer())


def build_graph(
    checkpointer: Checkpointer = None, store: BaseStore | None = None
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Compile the agent. A checkpointer is required for the clarify and approval pauses."""
    graph = StateGraph(ScoutState)
    graph.add_node("intake", intake)
    graph.add_node("clarify", clarify)
    graph.add_node("stop", stop)
    graph.add_node("plan", plan)
    graph.add_node("approve_plan", approve_plan)
    graph.add_node("fetch", fetch)
    graph.add_node("broaden", broaden)

    graph.add_edge(START, "intake")
    graph.add_conditional_edges("intake", route_after_intake)
    graph.add_edge("clarify", "intake")
    graph.add_edge("stop", END)
    graph.add_edge("plan", "approve_plan")
    graph.add_edge("approve_plan", "fetch")
    graph.add_conditional_edges("fetch", route_after_fetch, {"broaden": "broaden", "analyse": END})
    graph.add_edge("broaden", "fetch")
    return graph.compile(checkpointer=checkpointer, store=store)
