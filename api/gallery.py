"""Materialise a graph run once per recording. Serving a sample never starts the graph."""

import hashlib
import json
import os
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any, cast

from scout.sources.library import RecordedSearch, library
from scout.state import ScoutState


def identifier(item: RecordedSearch) -> str:
    return hashlib.sha256(item.request_text.encode()).hexdigest()[:16]


def folder(item: RecordedSearch) -> Path:
    """Local recordings take precedence over the bundled synthetic example."""
    key = identifier(item)
    live = Path("fixtures/live/reports") / key
    if live.exists() or any(Path("fixtures/live").glob("*/*.json")):
        return live
    return Path("tests/fixtures/reports") / key


def load(item: RecordedSearch) -> dict[str, Any]:
    path = folder(item)
    meta: dict[str, Any] = json.loads((path / "metadata.json").read_text())
    if meta.pop("recording") != asdict(item):
        raise ValueError("Recording changed")
    for name in ("brief", "metrics", "trace"):
        meta[name] = json.loads((path / f"{name}.json").read_text())
    meta["markdown"] = (path / "brief.md").read_text()
    return meta


def build(item: RecordedSearch, root: Path) -> None:
    """Use a fresh, preference-free thread and approve only the recorded query."""
    from scout.graph import build_graph, memory_checkpointer
    from scout.ui.runner import answer, new_run_config, start, step

    from .reports import project

    dest = root / identifier(item)
    if (dest / "metadata.json").exists():
        previous = load(item)
        if not any(
            "could not be analysed" in w for w in previous["brief"]["run_notes"]["warnings"]
        ):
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
    data = project(cast(ScoutState, state))
    for field in ("brief", "markdown", "metrics"):
        data.pop(field)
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
    for entry in library():
        try:
            build(entry, Path("fixtures/live/reports"))
        except Exception as exc:
            print(entry.request_text, type(exc).__name__, flush=True)
            failures.append(entry.request_text)
    if failures:
        raise SystemExit(1)
