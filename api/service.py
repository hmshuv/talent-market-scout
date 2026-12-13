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
from scout.sources.guarded import web_mode
from scout.sources.jsearch import get_jsearch_source
from scout.sources.public import admit_live_run
from scout.state import ScoutState, merge_postings
from scout.ui import runner

from .journal import Journal
from .reports import project


def admit(mode: SourceMode, key: str, ip: str, *, start: bool) -> None:
    """Recheck the server switch on resume, including for previously permitted searches."""
    if mode == "replay":
        return
    if not get_ui_settings().allow_live_mode or "jsearch" not in get_source_settings().sources:
        raise HTTPException(403, "Live search is off. Open a recorded sample instead.")
    client = get_jsearch_source().client
    if not client.settings.jsearch_api_key:
        raise HTTPException(503, "JSearch is unavailable. Open a recorded sample instead.")
    if not client.cache.budget_status(client.budget).remaining:
        raise HTTPException(
            429, "The live allowance has been used. Open a recorded sample instead."
        )
    if start and (refusal := admit_live_run(key, ip)):
        raise HTTPException(429, refusal.message)


def config(key: str, user: str) -> RunnableConfig:
    return runner.new_run_config(thread_id=key, user_id=user, runs_dir=str(Path("runs") / user))


def resume(graph: Any, key: str, user: str, pause_id: str, value: Any, mode: SourceMode) -> Any:
    current = restore(graph, config(key, user))
    pause = current.pause
    if not pause or pause.id != pause_id:
        raise HTTPException(409, "This pause is no longer active.")
    if pause.kind == "approve_plan":
        plan = current.values["plan"]
        if isinstance(value, dict):
            plan, _, warnings = apply_plan_edits(current.values["plan"], value)
            if warnings:
                raise HTTPException(422, "Check the title, location, days and target.")
        elif value != "approve":
            raise HTTPException(422, "Approve the plan or supply edits.")
        if mode == "replay" and isinstance(value, dict):
            token = web_mode.set(mode)
            try:
                check = recordings(plan, plan.title_variants[0])
            finally:
                web_mode.reset(token)
            if check and check["nothing_recorded"]:
                raise HTTPException(422, detail=check)
    elif (
        not isinstance(value, list)
        or len(value) != len(pause.payload["questions"])
        or not all(isinstance(a, str) and a.strip() for a in value)
    ):
        raise HTTPException(422, "Please answer each question.")
    return runner.answer(pause, value)


def execute(graph: Any, db: Journal, key: str, user: str, mode: SourceMode, payload: Any) -> None:
    """Persist custom events immediately and expose only the report projection of updates."""
    token = web_mode.set(mode)
    partial: ScoutState = {}

    def event(raw: Any) -> None:
        db.publish(key, {"type": "trace" if "event" in raw else "progress", **raw})

    def update(chunk: dict[str, Any]) -> None:
        for delta in chunk.values():
            if not isinstance(delta, dict):
                continue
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
            pause["topics"] = [q.about for q in state.get("pending_questions", [])]
            db.publish(key, {"type": "pause", **pause}, {"pause": pause})
        else:
            data = project(state)
            if notice := state.get("stop_notice"):
                data["stop"] = notice.model_dump()
            data["request"] = state["request"].model_dump(mode="json")
            db.publish(key, {"type": "complete"}, data)
    except Exception:
        logging.exception("Graph worker failed for %s", key)
        db.publish(
            key, {"type": "failed", "message": "The search was interrupted. Try a recorded sample."}
        )
    finally:
        web_mode.reset(token)
