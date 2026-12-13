"""search_jobs: one tool call searches every enabled source and merges what they return.

Why: the model plans one search; code decides where it runs (SOURCES) and keeps every
guarantee per source. A source that cannot be configured, is down or is out of budget adds a
warning and the others carry on; only when no source answers does the run have no data,
which the graph turns into a stop notice. Cross-source duplicates are removed by the fetch
node, which also sees the postings of earlier fetches.
"""

from __future__ import annotations

import logging
import sqlite3
import uuid
from collections.abc import Callable, Sequence
from contextvars import ContextVar
from typing import Annotated

from langchain_core.tools import InjectedToolArg, tool
from pydantic import BaseModel, Field

from scout.config import SOURCE_LABELS, ConfigError, SourceName, get_source_settings
from scout.schemas import Posting, SearchScope
from scout.sources.adzuna import get_adzuna_source
from scout.sources.base import Country, JobSource, SearchQuery, SourceResult
from scout.sources.countries import covers
from scout.sources.jsearch import get_jsearch_source

logger = logging.getLogger(__name__)
preferred: ContextVar[tuple[str, ...]] = ContextVar("preferred", default=())

PROCESS_RUN_ID = uuid.uuid4().hex
"""Default run id: one run per process. Long-lived hosts (Streamlit) pass the graph thread id."""

FACTORIES: dict[SourceName, Callable[[], JobSource]] = {
    "adzuna": get_adzuna_source,
    "jsearch": get_jsearch_source,
}


class SearchResult(BaseModel):
    """Every enabled source's result for one search_jobs call, merged."""

    postings: list[Posting] = Field(default_factory=list, description="Unique by id.")
    total_available: dict[str, int] = Field(
        default_factory=dict, description="Adzuna's match count per title variant (page 1)."
    )
    queries_run: list[str] = Field(default_factory=list, description="One line per page.")
    found: dict[str, dict[str, int | None]] = Field(
        default_factory=dict,
        description="Per title variant, postings per source label; None if no page was served.",
    )
    raw_count: int = Field(0, description="Postings returned before dedupe, all sources.")
    warnings: list[str] = Field(default_factory=list)
    answered: list[str] = Field(
        default_factory=list, description="Labels of the sources that served at least one page."
    )
    searched: list[str] = Field(default_factory=list, description="Labels of every source asked.")
    unrecorded: list[str] = Field(
        default_factory=list, description="Labels of the sources with no recording (replay)."
    )


def enabled_sources() -> tuple[list[JobSource], list[str]]:
    """The sources SOURCES enables, and a warning for each that cannot be set up.

    Raises ConfigError only if SOURCES itself is invalid.
    """
    sources: list[JobSource] = []
    warnings: list[str] = []
    for name in get_source_settings().sources:
        if preferred.get() and name not in preferred.get():
            continue
        try:
            sources.append(FACTORIES[name]())
        except (ConfigError, sqlite3.Error, OSError) as exc:
            label = SOURCE_LABELS[name]
            warnings.append(f"{label} is unavailable, so it was not searched: {exc}")
    return sources, warnings


def live_calls_left(run_id: str) -> dict[str, int | None]:
    """Per enabled source label: live calls this run may still make (None in replay)."""
    sources, _ = enabled_sources()
    return {source.label: source.live_calls_left(run_id) for source in sources}


def combine(results: Sequence[tuple[str, SourceResult]], warnings: list[str]) -> SearchResult:
    """Merge per-source results; the first source to return an id keeps it."""
    merged = SearchResult(warnings=list(warnings))
    seen: dict[str, Posting] = {}
    for label, result in results:
        for posting in result.postings:
            seen.setdefault(posting.id, posting)
        merged.total_available.update(result.total_available)
        merged.queries_run += [f"{label} {line}" for line in result.queries_run]
        for variant, count in result.found.items():
            merged.found.setdefault(variant, {})[label] = count
        merged.raw_count += result.raw_count
        merged.warnings += result.warnings
        if result.answered:
            merged.answered.append(label)
        merged.searched.append(label)
        if result.unrecorded:
            merged.unrecorded.append(label)
    merged.postings = list(seen.values())
    return merged


def search_all(query: SearchQuery) -> SearchResult:
    """Search every enabled source that covers the country, in SOURCES order (the plan
    states which; a source asked for a country it lacks would only fail). Never raises for
    a source's failure."""
    sources, warnings = enabled_sources()
    results: list[tuple[str, SourceResult]] = []
    for source in (s for s in sources if covers(s.name, query.country)):
        try:
            results.append((source.label, source.search(query)))
        except (sqlite3.Error, OSError) as exc:  # the local cache, not the API: still survivable
            logger.warning("%s search failed: %s", source.label, exc)
            warnings.append(f"{source.label} search failed: {exc}")
    return combine(results, warnings)


@tool
def search_jobs(
    title_variants: list[str],
    location: str,
    country: Country,
    max_days_old: int = 30,
    target_postings: int = 100,
    run_id: Annotated[str, InjectedToolArg] = PROCESS_RUN_ID,
    location_scope: Annotated[SearchScope, InjectedToolArg] = "city",
    remote: Annotated[bool, InjectedToolArg] = False,
) -> SearchResult:
    """Search job postings for up to 3 title variants in one location, on every enabled
    source (Adzuna: 50 postings a page; JSearch: 10 a page).

    Fetches page 1 per variant and source, then further pages only while under
    target_postings and within each source's call budget. Never raises for API problems:
    see the result's warnings. location_scope and remote come from the approved plan.
    """
    query = SearchQuery(
        title_variants=tuple(title_variants),
        location=location,
        country=country,
        max_days_old=max_days_old,
        target_postings=target_postings,
        run_id=run_id,
        scope=location_scope,
        remote=remote,
    )
    return search_all(query)
