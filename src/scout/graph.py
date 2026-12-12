"""Graph wiring: routing functions now; ``build_graph(checkpointer, store)`` once all nodes exist.

Why: nodes stay plain functions; all routing (clarify loop, broaden loop, batch fan-out) is
declared here so control flow can be read in one file. Route functions are pure and read only
state, so each is unit-tested without running a graph.
"""

from __future__ import annotations

from typing import Literal

from scout.nodes.intake import is_searchable
from scout.state import ScoutState

AfterIntake = Literal["clarify", "plan", "stop"]


def route_after_intake(state: ScoutState) -> AfterIntake:
    """Ask while intake has questions; plan once the request is searchable; otherwise stop."""
    if state.get("pending_questions"):
        return "clarify"
    request = state.get("request")
    return "plan" if request is not None and is_searchable(request) else "stop"
