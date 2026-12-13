"""The replay library: which searches have recordings, and whether a plan's queries do.

Why: replay serves only the exact pages that were recorded, keyed by the full query. A
request whose planned queries were never recorded can only end with no data, so the plan
card checks first and offers the recorded searches instead, and the stop screen suggests
only searches that will replay. Every recording carries the query it answered (store.py),
so the library is read from the fixture files themselves: nothing to keep in sync.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rapidfuzz import fuzz
from rapidfuzz.utils import default_process

from scout.analysis.hiring_terms import names_intern_level
from scout.config import ConfigError, SourceMode, SourceName, get_source_settings
from scout.knowledge import place_scope
from scout.schemas import COUNTRY_SEARCH_NAMES, Country, SearchPlan
from scout.sources import adzuna, jsearch
from scout.sources.base import SearchQuery
from scout.sources.countries import covers
from scout.sources.guarded import GuardedClient

FOLDERS: dict[SourceName, tuple[Path, ...]] = {
    "adzuna": (adzuna.FIXTURES_DIR, adzuna.SYNTHETIC_FIXTURES_DIR),
    "jsearch": (jsearch.FIXTURES_DIR, jsearch.SYNTHETIC_FIXTURES_DIR),
}
"""Local recordings first, then the committed synthetic ones, as replay reads them."""
CLIENTS: dict[SourceName, Callable[[], GuardedClient[Any]]] = {
    "adzuna": lambda: adzuna.get_adzuna_source().client,
    "jsearch": lambda: jsearch.get_jsearch_source().client,
}
JSEARCH_WINDOW_DAYS = {"today": 1, "3days": 3, "week": 7, "month": 30, "all": 90}
"""JSearch records its date_posted window; the plan states days (90: broadening's window)."""
CHECK_RUN = "recording-check"
"""A run id for building queries only: checking a recording never makes a call."""


@dataclass(frozen=True)
class RecordedSearch:
    """One title searched in one place, with the pages recorded for it."""

    source: SourceName
    variant: str
    location: str
    country: Country
    remote: bool
    max_days_old: int
    pages: int

    @property
    def country_wide(self) -> bool:
        return self.location.casefold() in {"", COUNTRY_SEARCH_NAMES[self.country].casefold()}

    @property
    def display_location(self) -> str:
        """Keep the UI and generated reports consistent with the case-folded query key."""
        return COUNTRY_SEARCH_NAMES[self.country] if self.country_wide else _title(self.location)

    @property
    def request_text(self) -> str:
        """'Software Engineer, Bangalore': what a user would type to ask for it."""
        remote = ", remote" if self.remote else ""
        return f"{_title(self.variant)}{remote}, {self.display_location}"

    def plan_edits(self) -> dict[str, Any]:
        """The plan edits that make a run replay exactly this recording."""
        return {
            "title_variants": [self.variant],
            "location": COUNTRY_SEARCH_NAMES[self.country] if self.country_wide else self.location,
            "location_scope": "country"
            if self.country_wide
            else place_scope(self.location, self.country) or "city",
            "country_code": self.country,
            "remote": self.remote,
            "max_days_old": self.max_days_old,
        }


ACRONYMS = frozenset({"ai", "ml", "ai/ml", "ui", "ux", "qa", "bi", "hr", "it", "sde", "nyc"})
"""Recorded queries are lower case; these words are shown in capitals ('AI Engineer')."""


def _title(text: str) -> str:
    """'ai engineer intern' -> 'AI Engineer Intern'; words already cased are kept."""
    return " ".join(
        word.upper() if word in ACRONYMS else word.capitalize() if word == word.lower() else word
        for word in text.split()
    )


def _from_record(source: SourceName, query: dict[str, Any]) -> RecordedSearch | None:
    """The search a recorded page belongs to; None for a record this code cannot read."""
    try:
        if source == "adzuna":
            what = str(query["what"])
            remote = what.endswith(f" {adzuna.REMOTE_KEYWORD}")
            variant = what.removesuffix(f" {adzuna.REMOTE_KEYWORD}") if remote else what
            where, days = str(query.get("where", "")), int(query["max_days_old"])
        else:
            variant, _, where = str(query["query"]).rpartition(" in ")
            remote = str(query.get("work_from_home", "")).lower() == "true"
            days = JSEARCH_WINDOW_DAYS[str(query["date_posted"])]
        country = query["country"]
    except (KeyError, ValueError, TypeError):
        return None
    if not variant or country not in COUNTRY_SEARCH_NAMES:
        return None
    return RecordedSearch(source, variant, where, country, remote, days, pages=1)


def _records(folder: Path) -> Iterable[dict[str, Any]]:
    """Each readable recording in the folder: its query and when it was recorded."""
    for path in sorted(folder.glob("*.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue  # an unreadable recording fails loudly when replayed, not here
        if isinstance(record, dict) and isinstance(record.get("query"), dict):
            yield record


def recorded_on(request_text: str) -> str | None:
    """When the newest page replayed for this request was recorded (ISO 8601), so the
    gallery can say how old a sample's postings are."""
    dates = [
        str(record["recorded_at"])
        for name, folders in FOLDERS.items()
        for folder in folders
        for record in _records(folder)
        if record.get("recorded_at")
        and (search := _from_record(name, record["query"])) is not None
        and search.request_text == request_text
    ]
    return max(dates, default=None)


def recorded_searches(sources: Iterable[SourceName] | None = None) -> list[RecordedSearch]:
    """Every recorded search of the given (default: enabled) sources, pages counted."""
    names = tuple(sources) if sources is not None else _enabled()
    found: dict[tuple[Any, ...], RecordedSearch] = {}
    pages: dict[tuple[Any, ...], set[int]] = {}
    for name in names:
        for folder in FOLDERS[name]:
            for record in _records(folder):
                query = record["query"]
                search = _from_record(name, query)
                if search is None:
                    continue
                key = (name, search.variant, search.location.casefold(), search.country,
                       search.remote, search.max_days_old)  # fmt: skip
                found.setdefault(key, search)
                pages.setdefault(key, set()).add(int(query.get("page", 1)))
    return [
        RecordedSearch(**{**search.__dict__, "pages": len(pages[key])})
        for key, search in found.items()
    ]


def library(sources: Iterable[SourceName] | None = None) -> list[RecordedSearch]:
    """One entry per request a user could replay (the most-paged source's record of it)."""
    best: dict[str, RecordedSearch] = {}
    for search in recorded_searches(sources):
        held = best.get(search.request_text)
        if held is None or search.pages > held.pages:
            best[search.request_text] = search
    return sorted(best.values(), key=lambda search: search.request_text)


LEVEL_WORDS = frozenset(
    {"intern", "internship", "trainee", "fresher", "graduate", "junior", "senior", "lead",
     "principal", "staff", "associate", "head", "chief", "remote"}
)  # fmt: skip
"""Words that say the level or mode, not the kind of job: dropped before taking the family."""


def role_family(role: str | None) -> str | None:
    """The kind of job: the title's head noun without level words ('Senior Data Analyst'
    -> 'analyst', 'Backend developer' -> 'developer', 'AI/ML Engineer Intern' -> 'engineer')."""
    words = [w for w in re.split(r"[^a-z0-9]+", (role or "").casefold()) if w]
    kept = [w for w in words if w not in LEVEL_WORDS]
    return kept[-1] if kept else None


def related(search: RecordedSearch, family: str | None, country: str | None) -> bool:
    """A suggestion must share the role family or the country: anything else ('AI/ML
    Engineer, Bangalore' for a DevRel search in Sweden) is noise, not a near miss."""
    same_family = family is not None and role_family(search.variant) == family
    return same_family or (country is not None and search.country == country)


def closest(
    role: str | None,
    searches: list[RecordedSearch],
    limit: int = 3,
    place: str | None = None,
    country: str | None = None,
) -> list[RecordedSearch]:
    """The related recorded searches (same role family or country) nearest a role, best
    first: role similarity (token set, with punctuation as spaces, so 'ai/ml engineer'
    contains 'ai engineer'), then the same city, then the same country, then the same level
    (an intern recording for an intern request). [] when none is related."""
    family = role_family(role)
    searches = [s for s in searches if related(s, family, country)]
    if not role:
        return searches[:limit]
    wanted = role.casefold()
    intern = names_intern_level(wanted)

    def rank(search: RecordedSearch) -> tuple[float, int, int, int]:
        similarity = fuzz.token_set_ratio(wanted, search.variant, processor=default_process)
        same_city = bool(place) and search.location.casefold() == (place or "").casefold()
        return (
            -similarity,
            0 if same_city else 1,
            0 if search.country == country else 1,
            0 if names_intern_level(search.variant) == intern else 1,
        )

    return sorted(searches, key=rank)[:limit]


# ---------------------------------------------------------------------------
# A plan's queries: recorded or not
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RecordingCheck:
    """For each replaying source, which planned titles have a recorded first page."""

    recorded: list[str]
    missing: list[str]

    @property
    def nothing_recorded(self) -> bool:
        return bool(self.missing) and not self.recorded


def _enabled() -> tuple[SourceName, ...]:
    try:
        return get_source_settings().sources
    except ConfigError:
        return ()


def source_mode(name: SourceName) -> SourceMode | None:
    """A source's mode, or None if it cannot be set up (its own warning says why)."""
    try:
        return CLIENTS[name]().mode
    except ConfigError:
        return None


def replay_only() -> bool:
    """True when no enabled source can make a live call: only recordings can answer."""
    modes = {source_mode(name) for name in _enabled()}
    return "live" not in modes


def check_plan(plan: SearchPlan) -> RecordingCheck | None:
    """Which planned queries replay can answer; None when a live source will search anyway."""
    if not replay_only():
        return None
    query = SearchQuery(
        tuple(plan.title_variants), plan.location, plan.country_code, plan.max_days_old,
        plan.target_postings, CHECK_RUN, plan.location_scope, plan.remote,
    )  # fmt: skip
    recorded: list[str] = []
    missing: list[str] = []
    for name in _enabled():
        if source_mode(name) is None or not covers(name, plan.country_code):
            continue
        client = CLIENTS[name]()
        for variant in plan.title_variants:
            first = client.page_query(variant, query, 1, None)
            line = f"{client.guard.label}: '{variant}' ({first.describe() if first else '-'})"
            has = first is not None and client.fixtures.exists(first.key)
            (recorded if has else missing).append(line)
    return RecordingCheck(recorded, missing)
