"""analysis_failed node: ads were found but the models could not analyse all or most of them.

Why: a brief built on the few ads a busy model got through would read "0 postings were found"
or describe a sample nobody chose. Instead the run pauses, says plainly what happened, lists
the ads it found with their links, and offers Retry analysis. A retry sends only the
unanalysed ads back to analysis on the same thread: the ads are already in state, so no job
API is called, and ads analysed before come from the extraction cache.
"""

from __future__ import annotations

import time
from typing import Any, Literal

from langgraph.types import interrupt

from scout.progress import report
from scout.schemas import FetchedAd
from scout.state import ScoutState

RETRY: Literal["retry"] = "retry"
STOP: Literal["stop"] = "stop"
CAPACITY = "the AI models are at capacity"
NO_RESULT = "the AI models didn't return a usable answer"


def at_capacity(state: ScoutState) -> bool:
    """Whether the latest attempt failed for lack of capacity, which a retry later can fix."""
    attempt = state.get("analysis_attempt", 0)
    return any(f.capacity for f in state.get("analysis_failures", []) if f.attempt == attempt)


def failure_message(state: ScoutState) -> str:
    """'Found 21 ads but couldn't analyse them right now (the AI models are at capacity).'"""
    fetched = len(state.get("postings", {}))
    unanalysed = len(state.get("unanalysed_ids", []))
    cause = CAPACITY if at_capacity(state) else NO_RESULT
    what = "them" if unanalysed == fetched else f"{unanalysed} of them"
    return f"Found {fetched} ads but couldn't analyse {what} right now ({cause})."


def fetched_ads(state: ScoutState) -> list[FetchedAd]:
    return [FetchedAd.of(posting) for posting in state.get("postings", {}).values()]


def analysis_failed(state: ScoutState) -> dict[str, Any]:
    """Pause with the ads found; resume with 'retry' (analyse again) or 'stop'."""
    message = failure_message(state)
    report("analysis_failed", message)
    reply = interrupt(
        {
            "kind": "analysis_failed",
            "message": message,
            "retry_note": "Retry analysis reuses these saved ads: no new job searches.",
            "ads": [ad.model_dump() for ad in fetched_ads(state)],
            "unanalysed": len(state.get("unanalysed_ids", [])),
            "attempt": state.get("analysis_attempt", 0),
        }
    )
    if reply != RETRY:
        report("analysis_failed", "Stopped without a brief")
        return {"retry_analysis": False}
    report("analysis_failed", "Retrying the analysis of the saved ads")
    return {
        "retry_analysis": True,
        "analysis_attempt": state.get("analysis_attempt", 0) + 1,
        # A fresh model-time budget: the first attempt's was spent waiting on busy models.
        "approved_at": time.time(),
    }
