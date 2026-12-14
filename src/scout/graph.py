"""Graph wiring: every node, edge and routing decision in one file.

Why: nodes stay plain functions; all routing (clarify loop, stop, broaden loop) is declared
here so control flow can be read in one place. Route functions are pure and read only state,
so each is unit-tested without running a graph.

Flow: intake -> clarify loop (or stop) -> plan -> approve_plan -> fetch -> broaden loop ->
fan-out (one Send per batch) -> analyse_batch -> merge -> compute_metrics -> write_brief ->
render. When all or most ads went unanalysed, merge -> analysis_failed (pause): Retry analysis
fans out the unanalysed ads again on the same thread; Stop ends with a stop notice.
"""

from __future__ import annotations

from functools import partial
from typing import Any, Literal

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore
from langgraph.types import Checkpointer, Send
from pydantic import BaseModel

from scout import schemas
from scout.config import get_settings
from scout.llm import bounded, intake_bounded
from scout.nodes.analyse_batch import BatchTask, analyse_batch, batches
from scout.nodes.analysis_failed import analysis_failed
from scout.nodes.approve_plan import approve_plan
from scout.nodes.broaden import broaden, should_broaden
from scout.nodes.clarify import clarify
from scout.nodes.compute_metrics import compute_metrics
from scout.nodes.fetch import MAX_STEPS, fetch
from scout.nodes.intake import intake, is_searchable
from scout.nodes.merge import analysis_stalled, merge
from scout.nodes.plan import plan
from scout.nodes.render import render
from scout.nodes.stop import stop
from scout.nodes.write_brief import write_brief
from scout.prompts.analyse_batch import INTERN_LEVEL
from scout.state import ScoutState
from scout.trace import traced

AfterIntake = Literal["clarify", "plan", "stop"]


def route_after_intake(state: ScoutState) -> AfterIntake:
    """Ask while intake has questions; plan once the request is searchable; otherwise stop."""
    if state.get("pending_questions"):
        return "clarify"
    request = state.get("request")
    return "plan" if request is not None and is_searchable(request) else "stop"


def fan_out(state: ScoutState, batch_size: int, only: list[str] | None = None) -> list[Send]:
    """One analyse_batch branch per batch (up to batch_size postings, split further when the
    ads are long: analyse_batch.batches), in fetch order (``only``: these ids, for a retry)."""
    wanted = None if only is None else set(only)
    postings = [
        posting
        for posting in state.get("postings", {}).values()
        if wanted is None or posting.id in wanted
    ]
    if not postings:
        return []
    request = state["request"]
    role = request.role or state["plan"].title_variants[0]
    if request.seniority == "intern":
        role = f"{role} ({INTERN_LEVEL})"
    scope = state["plan"] if state.get("wider_ids") else state.get("approved_scope", state["plan"])
    groups = batches(postings, batch_size, role, scope.place)
    return [
        Send(
            "analyse_batch",
            BatchTask(
                postings=batch,
                batch_number=number,
                batch_count=len(groups),
                role=role,
                location=scope.place,
                approved_at=state.get("approved_at"),
                attempt=state.get("analysis_attempt", 0),
            ),
        )
        for number, batch in enumerate(groups, start=1)
    ]


def route_after_fetch(
    state: ScoutState, batch_size: int
) -> Literal["broaden", "merge", "stop"] | list[Send]:
    """Broaden while too few relevant postings and a broadening step is left; otherwise send
    the postings to analysis in batches. With no postings at all, stop when no source
    answered (every one down or out of budget: a wider search would fail too) or when
    broadening is used up: a brief of zeros helps no one."""
    relevant = state.get("relevant_count", 0)
    attempts = state.get("broaden_attempts", 0)
    broaden = state.get("tool_steps", 0) < MAX_STEPS and should_broaden(
        relevant, attempts, state["plan"]
    )
    if not state.get("postings") and (not state.get("sources_answered") or not broaden):
        return "stop"
    if broaden:
        return "broaden"
    return fan_out(state, batch_size) or "merge"


def route_after_merge(state: ScoutState) -> Literal["analysis_failed", "compute_metrics"]:
    """Pause when all or most fetched ads went unanalysed; a brief from the rest would misstate
    the sample. With a minority missing, continue: merge has written the caveat."""
    unanalysed = len(state.get("unanalysed_ids", []))
    stalled = analysis_stalled(unanalysed, len(state.get("postings", {})))
    return "analysis_failed" if stalled else "compute_metrics"


def route_after_analysis_failed(
    state: ScoutState, batch_size: int
) -> Literal["merge", "stop"] | list[Send]:
    """Retry: only the unanalysed ads go back to analysis (no job API call). Stop: notice."""
    if not state.get("retry_analysis"):
        return "stop"
    return fan_out(state, batch_size, only=state.get("unanalysed_ids", [])) or "merge"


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
    """In-process checkpoints for tests; pauses survive within one process."""
    return InMemorySaver(serde=checkpoint_serializer())


def route_after_approval(state: ScoutState) -> Literal["intake", "fetch"]:
    """Deleting a default can leave the country unknown. Re-evaluate before searching."""
    return "intake" if state.get("reconsider") else "fetch"


def build_graph(
    checkpointer: Checkpointer = None,
    store: BaseStore | None = None,
    batch_size: int | None = None,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Compile the agent. A checkpointer is required for the clarify and approval pauses."""
    return scout_builder(batch_size).compile(checkpointer=checkpointer, store=store)


def scout_builder(
    batch_size: int | None = None, input_schema: type[Any] | None = None
) -> StateGraph[Any, Any, Any, Any]:
    """The agent's nodes and edges, uncompiled, so LangGraph Studio compiles the same graph.

    batch_size defaults to EXTRACT_BATCH_SIZE; it is bound into the route here so the route
    stays a pure function of state. input_schema is for Studio only (scout.studio).
    """
    size = batch_size or get_settings().extract_batch_size
    graph = StateGraph(ScoutState, input_schema=input_schema)
    graph.add_node("intake", traced(intake_bounded(intake)))
    graph.add_node("clarify", traced(bounded(clarify)))
    graph.add_node("stop", traced(bounded(stop)))
    graph.add_node("plan", traced(bounded(plan)))
    graph.add_node("approve_plan", traced(bounded(approve_plan)))
    graph.add_node("fetch", traced(bounded(fetch)))
    graph.add_node("broaden", traced(bounded(broaden)))
    graph.add_node("analyse_batch", traced(bounded(analyse_batch)), input_schema=BatchTask)
    graph.add_node("merge", traced(bounded(merge)))
    graph.add_node("analysis_failed", traced(bounded(analysis_failed)))
    graph.add_node("compute_metrics", traced(bounded(compute_metrics)))
    graph.add_node("write_brief", traced(bounded(write_brief)))
    graph.add_node("render", traced(bounded(render)))

    graph.add_edge(START, "intake")
    graph.add_conditional_edges("intake", route_after_intake)
    graph.add_edge("clarify", "intake")
    graph.add_edge("stop", END)
    graph.add_edge("plan", "approve_plan")
    graph.add_conditional_edges("approve_plan", route_after_approval)
    graph.add_conditional_edges(
        "fetch",
        partial(route_after_fetch, batch_size=size),
        ["broaden", "merge", "analyse_batch", "stop"],
    )
    graph.add_edge("broaden", "fetch")
    graph.add_edge("analyse_batch", "merge")
    graph.add_conditional_edges("merge", route_after_merge)
    graph.add_conditional_edges(
        "analysis_failed",
        partial(route_after_analysis_failed, batch_size=size),
        ["analyse_batch", "merge", "stop"],
    )
    graph.add_edge("compute_metrics", "write_brief")
    graph.add_edge("write_brief", "render")
    graph.add_edge("render", END)
    return graph
