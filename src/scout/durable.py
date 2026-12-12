"""Durable app/CLI resources. Tests inject the in-memory checkpointer into build_graph."""

import sqlite3
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite import SqliteSaver

from scout.graph import build_graph, checkpoint_serializer
from scout.memory import open_store
from scout.ui.runner import Pause, Step


def durable_graph(directory: Path = Path(".cache")) -> Any:
    """Separate connections prevent checkpoint and store transactions from nesting."""
    store = open_store(directory / "memory.sqlite")
    conn = sqlite3.connect(directory / "threads.sqlite", check_same_thread=False, timeout=10)
    saver = SqliteSaver(conn, serde=checkpoint_serializer())
    saver.setup()
    return build_graph(checkpointer=saver, store=store)


def restore(graph: Any, config: RunnableConfig) -> Step:
    """A thread id alone must not grant access to another user's answers."""
    state = graph.get_state(config)
    user = config["configurable"]["user_id"]
    if not state.interrupts or state.values.get("owner") != user:
        raise ValueError("No paused run for this profile and thread.")
    raw = state.interrupts[0]
    return Step(Pause(raw.id, raw.value["kind"], raw.value), dict(state.values))
