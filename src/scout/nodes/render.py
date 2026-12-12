"""render node: write the brief as JSON and client Markdown, plus the run's transcript.

Why: the brief is the deliverable, so every run leaves the same three files behind in
runs/<timestamp>_<slug>/ (the layout of samples/): brief.json for machines, brief.md for
the client, transcript.json for a reviewer (questions, answers, plan, edits and the
technical record). Rendering is
deterministic templating; a disk error becomes a warning, and the brief stays in state.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig

from scout.brief.markdown import render_markdown
from scout.progress import report
from scout.schemas import MarketBrief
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


def _runs_dir(config: RunnableConfig | None) -> Path:
    configured = (config or {}).get("configurable", {}).get("runs_dir")
    return Path(configured) if configured else DEFAULT_RUNS_DIR


def render(state: ScoutState, config: RunnableConfig) -> dict[str, Any]:
    """Render the brief and save brief.json, brief.md and transcript.json."""
    brief = state.get("brief")
    if brief is None:  # write_brief always sets one; guard so a bad resume cannot crash here
        return {"warnings": ["No brief was produced, so nothing was rendered."]}
    markdown = render_markdown(brief, state.get("postings", {}), state["request"].raw_text)
    folder = run_folder(brief, _runs_dir(config))
    try:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "brief.json").write_text(brief.model_dump_json(indent=2), encoding="utf-8")
        (folder / "brief.md").write_text(markdown, encoding="utf-8")
        record = json.dumps(transcript(state, brief), indent=2, ensure_ascii=False)
        (folder / "transcript.json").write_text(record, encoding="utf-8")
    except OSError as exc:
        report("render", f"Could not save the brief: {exc}")
        return {"brief_markdown": markdown, "warnings": [f"Could not save the brief: {exc}"]}
    report("render", f"Saved the brief: {folder}")
    return {"brief_markdown": markdown, "output_dir": str(folder)}
