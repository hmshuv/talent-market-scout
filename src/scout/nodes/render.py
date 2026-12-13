"""render node: write the brief as JSON and client Markdown, plus the run's records.

Why: the brief is the deliverable, so every run leaves the same files behind in
runs/<timestamp>_<slug>/ (the layout of samples/): brief.json for machines, brief.md for
the client, transcript.json for a reviewer (questions, answers, plan, edits and the
technical record), metrics.json (every computed figure with its posting ids) and
evidence.json (title, employer and link of each cited posting), so a saved run can be
re-opened and charted in the UI exactly as it was. Rendering is deterministic templating;
the trace wrapper adds trace.json after render finishes. On a disk error the brief stays in state.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from uuid import uuid4

from langchain_core.runnables import RunnableConfig

from scout import memory
from scout.brief.markdown import public_url, render_markdown
from scout.progress import report
from scout.schemas import MarketBrief, Posting
from scout.state import ScoutState

DEFAULT_RUNS_DIR = Path("runs")
"""Gitignored; the two required sample runs are copied from here into samples/."""


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.casefold()).strip("-") or "brief"


def run_folder(brief: MarketBrief, runs_dir: Path) -> Path:
    stamp = f"{brief.generated_at:%Y%m%d-%H%M%S}"
    return runs_dir / f"{stamp}_{slugify(f'{brief.role} {brief.location}')}"


def transcript(state: ScoutState, brief: MarketBrief) -> dict[str, Any]:
    """What the human said and decided during the run, and how the run was served."""
    plan = state.get("plan")
    return {
        "request": state["request"].raw_text,
        "questions": [qa.model_dump() for qa in state.get("clarifications", [])],
        "approved_plan": plan.model_dump() if plan is not None else None,
        "plan_edits": state.get("plan_edits", []),
        "searches": brief.run_notes.searches,
        "technical": brief.run_notes.technical.model_dump(),
    }


def evidence(brief: MarketBrief, postings: Mapping[str, Posting]) -> dict[str, dict[str, Any]]:
    """The postings the brief cites, as a reader needs them: what, who, where to read it."""
    cited = dict.fromkeys(pid for insight in brief.insights for pid in insight.evidence_ids)
    return {
        pid: {
            "title": postings[pid].title,
            "company": postings[pid].company,
            "url": public_url(postings[pid]),
            "source": postings[pid].source,
            "publisher": postings[pid].publisher,
        }
        for pid in cited
        if pid in postings
    }


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _runs_dir(config: RunnableConfig | None) -> Path:
    configured = (config or {}).get("configurable", {}).get("runs_dir")
    return Path(configured) if configured else DEFAULT_RUNS_DIR


def render(state: ScoutState, config: RunnableConfig) -> dict[str, Any]:
    """Render the brief and save it with the run's transcript, metrics and evidence."""
    brief = state.get("brief")
    if brief is None:  # write_brief always sets one; guard so a bad resume cannot crash here
        return {"warnings": ["No brief was produced, so nothing was rendered."]}
    markdown = render_markdown(brief, state.get("postings", {}), f"{brief.role}, {brief.location}")
    folder = run_folder(brief, _runs_dir(config))
    try:
        # The same role can finish twice in one second. Never overwrite earlier evidence.
        try:
            folder.mkdir(parents=True)
        except FileExistsError:
            folder = folder.with_name(f"{folder.name}_{uuid4().hex[:12]}")
            folder.mkdir()
        (folder / "brief.json").write_text(brief.model_dump_json(indent=2), encoding="utf-8")
        (folder / "brief.md").write_text(markdown, encoding="utf-8")
        _write_json(folder / "transcript.json", transcript(state, brief))
        if (metrics := state.get("metrics")) is not None:
            (folder / "metrics.json").write_text(metrics.model_dump_json(indent=2), "utf-8")
        _write_json(folder / "evidence.json", evidence(brief, state.get("postings", {})))
    except OSError as exc:
        report("render", f"Could not save the brief: {exc}")
        return {"brief_markdown": markdown, "warnings": [f"Could not save the brief: {exc}"]}
    notes = []
    if metrics is not None and "plan" in state:
        try:
            memory.snapshot(
                state.get("approved_scope", state["plan"]), metrics, folder.name, state["request"]
            )
        except (sqlite3.Error, OSError) as exc:
            notes.append(f"Snapshot unavailable: {exc}")
    report("render", f"Saved the brief: {folder}")
    return {
        "brief_markdown": markdown,
        "output_dir": str(folder),
        **({"tech_notes": notes} if notes else {}),
    }
