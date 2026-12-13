"""Materialise a graph run once per recording. Serving a sample never starts the graph."""

import hashlib
import json
import os
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

from scout.schemas import MarketBrief, MarketMetrics
from scout.sources.library import RecordedSearch, library, recorded_on
from scout.state import ScoutState

from .reports import present, project, saved_markdown


def identifier(item: RecordedSearch) -> str:
    return hashlib.sha256(item.request_text.encode()).hexdigest()[:16]


def folder(item: RecordedSearch) -> Path:
    """Local recordings take precedence over the bundled synthetic example."""
    key = identifier(item)
    live = Path("fixtures/live/reports") / key
    if live.exists() or any(Path("fixtures/live").glob("*/*.json")):
        return live
    return Path("tests/fixtures/reports") / key


def _saved(path: Path) -> tuple[MarketMetrics, MarketBrief]:
    """The sample's metrics and brief, validated: a malformed file is refused, not served."""
    metrics = MarketMetrics.model_validate_json((path / "metrics.json").read_text())
    return metrics, MarketBrief.model_validate_json((path / "brief.json").read_text())


def load(item: RecordedSearch) -> dict[str, Any]:
    """The saved run's posting-level view (age bins, evidence links) plus every figure
    re-presented by the current code from its validated metrics and brief."""
    path = folder(item)
    meta: dict[str, Any] = json.loads((path / "metadata.json").read_text())
    if meta.pop("recording") != asdict(item):
        raise ValueError("Recording changed")
    stored = {key: meta[key] for key in ("weeks", "synthetic", "evidence")}
    metrics, brief = _saved(path)
    return {
        **stored,
        **present(metrics, brief),
        "trace": json.loads((path / "trace.json").read_text()),
        "markdown": saved_markdown(metrics, brief, stored["evidence"], item.request_text),
    }


def entry(item: RecordedSearch) -> dict[str, Any]:
    """A gallery row: '30 postings · recorded 12 Dec'. Unreadable samples are still listed
    (opening one explains the problem) but without figures."""
    try:
        postings: int | None = _postings(folder(item) / "metrics.json")
    except (OSError, ValueError):
        postings = None
    return {
        "id": identifier(item),
        "title": item.request_text,
        "pages": item.pages,
        "postings": postings,
        "recorded_at": recorded_on(item.request_text),
    }


def _postings(path: Path) -> int:
    return MarketMetrics.model_validate_json(path.read_text()).demand.relevant_count


def _servable(dest: Path, item: RecordedSearch) -> bool:
    """Keep a built sample only while it was built from this recording, the current schemas
    accept it and every posting was analysed; anything else is rebuilt rather than served
    stale (a recording that gained pages would otherwise be skipped here and refused by load)."""
    try:
        meta = json.loads((dest / "metadata.json").read_text())
        _, brief = _saved(dest)
    except (OSError, ValueError):
        return False
    if meta.get("recording") != asdict(item):
        return False
    return not any("could not be analysed" in w for w in brief.run_notes.warnings)


def build(item: RecordedSearch, root: Path) -> None:
    """Use a fresh, preference-free thread and approve only the recorded query."""
    from scout.graph import build_graph, memory_checkpointer
    from scout.ui.runner import answer, new_run_config, start, step

    dest = root / identifier(item)
    if _servable(dest, item):
        return
    from scout.sources.library import replay_only

    if not replay_only():
        raise ValueError("Gallery preparation requires replay mode")
    graph = build_graph(checkpointer=memory_checkpointer())
    config = new_run_config()
    run = step(graph, start(item.request_text), config, lambda _: None)
    while run.pause:
        if run.pause.kind == "clarify":
            reply: Any = [
                item.display_location if q.about == "location" else item.variant
                for q in run.values["pending_questions"]
            ]
        else:
            reply = {**item.plan_edits(), "location": item.display_location}
        run = step(graph, answer(run.pause, reply), config, lambda _: None)
    state = run.values
    if not state.get("extractions") or not state.get("brief"):
        raise ValueError("No usable extractions")
    if set(state["postings"]) - set(state["extractions"]) - set(state.get("irrelevant_ids", [])):
        raise ValueError("Incomplete extraction. Retry with the cache before publishing.")
    # Only the posting-level view is stored; load() re-presents every figure from metrics.
    projected = project(cast(ScoutState, state))
    data = {key: projected[key] for key in ("weeks", "synthetic", "evidence")}
    data["recording"] = asdict(item)
    dest.mkdir(parents=True, exist_ok=True)
    for file in ("brief.json", "metrics.json", "brief.md", "trace.json"):
        shutil.copyfile(Path(state["output_dir"]) / file, dest / file)
    (dest / "metadata.tmp").write_text(json.dumps(data, ensure_ascii=False, indent=2))
    (dest / "metadata.tmp").replace(dest / "metadata.json")
    print(item.request_text, len(state["extractions"]), state.get("models_used", []), flush=True)


if __name__ == "__main__":
    os.environ.update(
        ADZUNA_MODE="replay",
        JSEARCH_MODE="replay",
        SOURCES="adzuna,jsearch",
        OWNER_MODE="false",
        ALLOW_LIVE_MODE="false",
    )
    failures = []
    for recorded in library():
        try:
            build(recorded, Path("fixtures/live/reports"))
        except Exception as exc:
            print(recorded.request_text, type(exc).__name__, flush=True)
            failures.append(recorded.request_text)
    if failures:
        raise SystemExit(1)
