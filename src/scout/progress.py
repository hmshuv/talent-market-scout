"""Progress events: one short line per step, sent through LangGraph's custom stream.

Why: a run waits on slow LLM and API calls; telling the user "Analysing batch 2/3" beats a
silent terminal. Events go through get_stream_writer so the CLI and the UI read the same
stream (stream_mode="custom") and nodes never print.
"""

from __future__ import annotations

import logging
from typing import TypedDict

from langgraph.config import get_stream_writer

logger = logging.getLogger(__name__)


class ProgressEvent(TypedDict):
    """What a client receives on the custom stream: which node, and a sentence about it."""

    node: str
    message: str


def report(node: str, message: str) -> None:
    """Emit a progress event; outside a graph run (unit tests, scripts) only log it."""
    logger.info("[%s] %s", node, message)
    try:
        writer = get_stream_writer()
    except RuntimeError:  # called outside a runnable context: nobody is listening
        return
    writer(ProgressEvent(node=node, message=message))
