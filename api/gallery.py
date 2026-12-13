"""Materialise a graph run once per recording. Serving a sample never starts the graph.

python -m api.gallery builds the local samples; python -m api.gallery --bake copies the
servable ones into samples/gallery, the committed gallery the hosted image serves."""

import hashlib
import json
import os
import shutil
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

from scout.narrate import narrate
from scout.schemas import MarketBrief, MarketMetrics
from scout.sources.library import RecordedSearch, library, recorded_on
from scout.state import ScoutState

from .reports import present, project, saved_markdown

BAKED = Path("samples/gallery")
"""Gallery samples baked into the image: each brief, its metrics, trace and the posting-level
view (titles, employers, links, ages; no ad text or raw responses). They are committed, so
the hosted gallery works after every restart, when no recording is present."""
LIVE = Path("fixtures/live/reports")
EVIDENCE_FIELDS = ("title", "company", "url", "source", "age")
"""What a baked sample keeps of each posting: enough to cite it and link to it."""


@dataclass(frozen=True)
class Sample:
    """A servable gallery entry: the search it answers and the folder holding its run."""

    search: RecordedSearch
    path: Path
    recorded_at: str | None


def identifier(item: RecordedSearch) -> str:
    return hashlib.sha256(item.request_text.encode()).hexdigest()[:16]


def folder(item: RecordedSearch) -> Path:
    """Local recordings take precedence over the bundled synthetic example."""
    key = identifier(item)
    live = LIVE / key
    if live.exists() or any(Path("fixtures/live").glob("*/*.json")):
        return live
    return Path("tests/fixtures/reports") / key


def recorded(item: RecordedSearch) -> Sample:
    """A sample built from a recording on this machine (python -m api.gallery)."""
    return Sample(item, folder(item), recorded_on(item.request_text))


def baked(path: Path) -> Sample:
    """A committed sample: its metadata names the search and when it was recorded."""
    meta = json.loads((path / "metadata.json").read_text())
    return Sample(RecordedSearch(**meta["recording"]), path, meta.get("recorded_at"))


def catalog() -> dict[str, Sample]:
    """Every sample by id: this machine's recordings first, then the baked samples, then the
    synthetic example, so the best available version of each search is the one served."""
    local = [recorded(item) for item in library()]
    ordered = [
        # An extended recording is not a completed brief. Let a self-contained
        # baked sample win until local analysis has caught up with the new pages.
        *(s for s in local if s.path.is_relative_to(LIVE) and _servable(s.path, s.search)),
        *(baked(meta.parent) for meta in sorted(BAKED.glob("*/metadata.json"))),
        *(s for s in local if not s.path.is_relative_to(LIVE)),
    ]
    found: dict[str, Sample] = {}
    for sample in ordered:
        found.setdefault(identifier(sample.search), sample)
    return dict(sorted(found.items(), key=lambda pair: pair[1].search.request_text))


def _saved(path: Path) -> tuple[MarketMetrics, MarketBrief]:
    """The sample's metrics and brief, validated: a malformed file is refused, not served."""
    metrics = MarketMetrics.model_validate_json((path / "metrics.json").read_text())
    return metrics, MarketBrief.model_validate_json((path / "brief.json").read_text())


def load(sample: Sample) -> dict[str, Any]:
    """The saved run's posting-level view (age bins, evidence links) plus every figure
    re-presented by the current code from its validated metrics and brief."""
    meta: dict[str, Any] = json.loads((sample.path / "metadata.json").read_text())
    if meta.pop("recording") != asdict(sample.search):
        raise ValueError("Recording changed")
    stored = {key: meta[key] for key in ("weeks", "synthetic", "evidence")}
    metrics, brief = _saved(sample.path)
    return {
        **stored,
        **present(metrics, brief, dated={pid for week in stored["weeks"] for pid in week["ids"]}),
        "trace": [narrated(row) for row in json.loads((sample.path / "trace.json").read_text())],
        "markdown": saved_markdown(metrics, brief, stored["evidence"], sample.search.request_text),
    }


def narrated(row: dict[str, Any]) -> dict[str, Any]:
    """A saved event with the narration the current code gives it (older traces have none)."""
    say = narrate(row)
    return {**row, "say": say} if say else row


def entry(sample: Sample) -> dict[str, Any]:
    """A gallery row: '30 postings · recorded 12 Dec'. Unreadable samples are still listed
    (opening one explains the problem) but without figures."""
    try:
        postings: int | None = _postings(sample.path / "metrics.json")
    except (OSError, ValueError):
        postings = None
    return {
        "id": identifier(sample.search),
        "title": sample.search.request_text,
        "pages": sample.search.pages,
        "postings": postings,
        "recorded_at": sample.recorded_at,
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


def bake(sample: Sample, root: Path = BAKED) -> None:
    """Copy a servable local sample into the committed gallery: the files load() reads, with
    each posting cut to EVIDENCE_FIELDS. brief.md is left out: load() renders the download."""
    load(sample)  # refuse to bake what the current code would refuse to serve
    dest = root / identifier(sample.search)
    dest.mkdir(parents=True, exist_ok=True)
    for file in ("brief.json", "metrics.json", "trace.json"):
        shutil.copyfile(sample.path / file, dest / file)
    meta = json.loads((sample.path / "metadata.json").read_text())
    meta["evidence"] = {
        key: {field: posting[field] for field in EVIDENCE_FIELDS if field in posting}
        for key, posting in meta["evidence"].items()
    }
    meta["recorded_at"] = sample.recorded_at
    (dest / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")


def bake_all() -> None:
    """--bake: copy every servable local sample into the committed gallery (no model call)."""
    for sample in catalog().values():
        if sample.path.is_relative_to(LIVE) and _servable(sample.path, sample.search):
            bake(sample)
            print("baked", sample.search.request_text, flush=True)


def build_all() -> None:
    """Build or rebuild each recording's sample in replay mode (model calls, no job API)."""
    os.environ.update(
        ADZUNA_MODE="replay",
        JSEARCH_MODE="replay",
        SOURCES="adzuna,jsearch",
        OWNER_MODE="false",
        ALLOW_LIVE_MODE="false",
    )
    failures = []
    for item in library():
        try:
            build(item, LIVE)
        except Exception as exc:
            print(item.request_text, type(exc).__name__, flush=True)
            failures.append(item.request_text)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    bake_all() if "--bake" in sys.argv else build_all()
