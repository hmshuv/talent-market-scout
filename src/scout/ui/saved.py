"""Finished runs as the UI shows them: from a run folder on disk, or from the graph's state.

Why: a run just finished and a sample run opened from samples/ must look identical, so
both become the same RunRecord (brief, metrics, evidence and the files to download).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from pydantic import ValidationError

from scout.nodes.render import evidence, transcript
from scout.schemas import MarketBrief, MarketMetrics
from scout.state import ScoutState

SAMPLES_DIR = Path("samples")
RUNS_DIR = Path("runs")
DOWNLOADS = (
    "trace.json",
    "brief.md",
    "brief.json",
    "transcript.json",
    "metrics.json",
    "evidence.json",
)


class SavedRunError(Exception):
    """A run folder that cannot be shown, with a reason a person can act on."""


@dataclass(frozen=True)
class RunRecord:
    brief: MarketBrief
    metrics: MarketMetrics | None
    evidence: dict[str, dict[str, Any]]
    markdown: str
    files: dict[str, bytes] = field(default_factory=dict)
    """File name -> contents, for the download buttons."""

    @property
    def uses_adzuna(self) -> bool:
        """Adzuna's terms ask for 'Jobs by Adzuna' wherever its data is shown."""
        return "Adzuna" in self.brief.run_notes.source_split


def _json(folder: Path, name: str) -> Any:
    path = folder / name
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def load_run(folder: Path) -> RunRecord:
    """A saved run. Raises SavedRunError if brief.json is missing or invalid."""
    try:
        brief = MarketBrief.model_validate_json((folder / "brief.json").read_text("utf-8"))
        raw_metrics = _json(folder, "metrics.json")
        metrics = MarketMetrics.model_validate(raw_metrics) if raw_metrics else None
    except (OSError, ValidationError, ValueError) as exc:
        raise SavedRunError(f"{folder} does not hold a readable brief.json: {exc}") from exc
    markdown_path = folder / "brief.md"
    files = {name: (folder / name).read_bytes() for name in DOWNLOADS if (folder / name).is_file()}
    return RunRecord(
        brief=brief,
        metrics=metrics,
        evidence=_json(folder, "evidence.json") or {},
        markdown=markdown_path.read_text("utf-8") if markdown_path.is_file() else "",
        files=files,
    )


def from_state(values: Mapping[str, Any]) -> RunRecord:
    """A run just finished: its saved folder, or its state if saving failed."""
    folder = values.get("output_dir")
    if folder:
        try:
            return load_run(Path(folder))
        except SavedRunError:
            pass  # the folder was removed or damaged; the state still holds the brief
    brief: MarketBrief = values["brief"]
    markdown = values.get("brief_markdown", "")
    record = json.dumps(transcript(cast(ScoutState, values), brief), indent=2, ensure_ascii=False)
    return RunRecord(
        brief=brief,
        metrics=values.get("metrics"),
        evidence=evidence(brief, values.get("postings", {})),
        markdown=markdown,
        files={
            "brief.md": markdown.encode(),
            "brief.json": brief.model_dump_json(indent=2).encode(),
            "transcript.json": record.encode(),
        },
    )


def list_runs(roots: Iterable[Path] = (SAMPLES_DIR, RUNS_DIR)) -> list[Path]:
    """Run folders holding a brief.json: samples first, then local runs, newest first."""
    found: list[Path] = []
    for root in roots:
        if root.is_dir():
            runs = [p for p in root.iterdir() if (p / "brief.json").is_file()]
            found += sorted(runs, key=lambda p: p.name, reverse=True)
    return found
