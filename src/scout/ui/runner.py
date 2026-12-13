"""Drive the graph for an interactive client, one step at a time.

Why: the CLI and the web UI must run the same compiled graph the same way. A step streams
until the graph pauses (clarify, approve_plan) or ends, forwarding progress events as they
arrive; the client answers a pause by resuming with {interrupt id: value}. Keyed by id
because a bare dict resume value would be read as a map of interrupt ids.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from scout.progress import ProgressEvent
from scout.schemas import HiringRequest

OnEvent = Callable[[ProgressEvent], None]


@dataclass(frozen=True)
class Pause:
    """The graph is waiting for the user: what kind of answer, and what to show them."""

    id: str
    kind: str
    payload: Mapping[str, Any]


@dataclass
class Step:
    """Where a step left the run: a pause to answer, or None when the run has ended."""

    pause: Pause | None
    values: dict[str, Any]
    events: list[ProgressEvent] = field(default_factory=list)


def new_run_config(**configurable: Any) -> RunnableConfig:
    """A fresh thread: each run has its own checkpoints and its own per-run call caps."""
    return {"configurable": {"thread_id": uuid.uuid4().hex, **configurable}}


def start(request_text: str) -> dict[str, Any]:
    return {"request": HiringRequest(raw_text=request_text)}


def answer(pause: Pause, value: Any) -> Command[Any]:
    return Command(resume={pause.id: value})


def step(
    graph: Any,
    payload: Any,
    config: RunnableConfig,
    on_event: OnEvent,
    on_update: Callable[[dict[str, Any]], None] | None = None,
) -> Step:
    """Run until the next pause or the end, calling on_event for each progress event."""
    pause: Pause | None = None
    events: list[ProgressEvent] = []
    if isinstance(payload, dict) and "request" in payload:
        payload = {**payload, "owner": config.get("configurable", {}).get("user_id", "")}
    for mode, chunk in graph.stream(payload, config, stream_mode=["custom", "updates"]):
        if mode == "custom":
            events.append(chunk)
            on_event(chunk)
        elif "__interrupt__" in chunk:
            raw = chunk["__interrupt__"][0]
            pause = Pause(id=raw.id, kind=str(raw.value.get("kind")), payload=raw.value)
        elif on_update:
            on_update(chunk)
    return Step(pause=pause, values=dict(graph.get_state(config).values), events=events)
