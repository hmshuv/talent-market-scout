"""Web lifecycle for the shared checkpointed graph. No request can set a graph config."""

import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

from fastapi import HTTPException
from langchain_core.runnables import RunnableConfig

from scout.config import SourceMode, get_source_settings, get_ui_settings
from scout.durable import restore
from scout.nodes.approve_plan import apply_plan_edits, recordings
from scout.schemas import HiringRequest
from scout.sources.guarded import web_mode
from scout.sources.jsearch import get_jsearch_source
from scout.state import ScoutState, merge_postings
from scout.ui import runner

from .journal import Journal
from .reports import project
from .web import run_id


def live_available() -> bool:
    """Whether a new search may call JSearch: the operator's switch (ALLOW_LIVE_MODE), the
    source enabled with its key, and credits left after the visitors' reserve. Visitor caps
    are still checked before every call (sources/public.py)."""
    if not get_ui_settings().allow_live_mode or "jsearch" not in get_source_settings().sources:
        return False
    client = get_jsearch_source().client
    if not client.settings.jsearch_api_key:
        return False
    return client.cache.budget_status(client.budget).remaining > 0


def run_mode(started: SourceMode | None = None) -> SourceMode:
    """The server picks the mode, never the page: live when a call is possible (a recorded
    search is still served from its recording, see guarded.web_mode), else saved data.
    Rechecked on every resume, so a switch turned off or a budget spent mid-run moves a live
    run to saved data instead of refusing it; a run started on saved data stays there."""
    if started == "replay":
        return "replay"
    return "live" if live_available() else "replay"


def config(key: str, user: str) -> RunnableConfig:
    return runner.new_run_config(thread_id=key, user_id=user, runs_dir=str(Path("runs") / user))


def check_edits(
    graph: Any, key: str, user: str, pause_id: str, value: Any, mode: SourceMode
) -> dict[str, Any] | None:
    """A preview and an approval must validate exactly the same plan."""
    current = restore(graph, config(key, user))
    pause = current.pause
    if not pause or pause.id != pause_id or pause.kind != "approve_plan":
        raise HTTPException(409, "A plan is not pending.")
    if not isinstance(value, dict):
        raise HTTPException(422, "Supply the edited fields.")
    plan, _, warnings = apply_plan_edits(current.values["plan"], value)
    if warnings:
        raise HTTPException(422, "Check the title, location, days and target.")
    if mode != "replay":
        return None
    token = web_mode.set(mode)
    try:
        return recordings(plan, plan.title_variants[0])
    finally:
        web_mode.reset(token)


def resume(
    graph: Any,
    key: str,
    user: str,
    pause_id: str,
    value: Any,
    mode: SourceMode,
    remember: bool = False,
) -> Any:
    current = restore(graph, config(key, user))
    pause = current.pause
    if not pause or pause.id != pause_id:
        raise HTTPException(409, "This pause is no longer active.")
    if pause.kind == "approve_plan":
        if isinstance(value, dict) and set(value) == {"remove_default"}:
            if not isinstance(value["remove_default"], str) or value[
                "remove_default"
            ] not in current.values.get("saved_fields", {}):
                raise HTTPException(422, "Unknown saved preference.")
        elif value != "approve":
            check = check_edits(graph, key, user, pause_id, value, mode)
            if check and check["nothing_recorded"]:
                raise HTTPException(422, detail=check)
    elif pause.kind == "analysis_failed":
        if value not in ("retry", "stop"):
            raise HTTPException(422, "Choose retry or stop.")
    elif (
        not isinstance(value, list)
        or len(value) != len(pause.payload["questions"])
        or not all(isinstance(a, str) and a.strip() for a in value)
    ):
        raise HTTPException(422, "Please answer each question.")
    if pause.kind == "clarify" and remember and not current.values.get("parent_run"):
        value = {"answers": value, "remember": True}
    return runner.answer(pause, value)


def heading(request: HiringRequest) -> str:
    """Incomplete requests should never leak verbatim into the report panel."""
    return f"{request.role or 'Role needed'} · {request.location or 'location needed'}"


def execute(graph: Any, db: Journal, key: str, user: str, mode: SourceMode, payload: Any) -> None:
    """Persist custom events immediately and expose only the report projection of updates."""
    token, run = web_mode.set(mode), run_id.set(key)
    partial: ScoutState = {}

    def event(raw: Any) -> None:
        db.publish(key, {"type": "trace" if "event" in raw else "progress", **raw})

    def update(chunk: dict[str, Any]) -> None:
        for delta in chunk.values():
            if not isinstance(delta, dict):
                continue
            if "request" in delta:
                db.publish(key, {"type": "parsed", "title": heading(delta["request"])})
            if "postings" in delta:
                partial["postings"] = merge_postings(partial.get("postings", {}), delta["postings"])
                db.publish(key, {"type": "fetched", "count": len(partial["postings"])})
            if "metrics" in delta:
                partial["metrics"] = delta["metrics"]
                db.publish(key, {"type": "metrics", **project(partial)})

    try:
        result = runner.step(graph, payload, config(key, user), event, update)
        state = cast(ScoutState, result.values)
        if result.pause:
            pause = asdict(result.pause)
            pause["title"] = heading(state["request"])
            pause["topics"] = [q.about for q in state.get("pending_questions", [])]
            db.publish(key, {"type": "pause", **pause}, {"pause": pause})
        else:
            data = project(state)
            if notice := state.get("stop_notice"):
                data["stop"] = notice.model_dump()
            data["request"] = state["request"].model_dump(mode="json")
            db.publish(key, {"type": "complete"}, data)
    except Exception:
        logging.exception("Graph worker failed")
        db.publish(
            key, {"type": "failed", "message": "The search was interrupted. Try a recorded sample."}
        )
    finally:
        web_mode.reset(token)
        run_id.reset(run)
