"""Which enabled job sources can search a country, and what to say when none can.

Why: a country is searchable only through a source that covers it (Adzuna: its 19 country
sites; JSearch: any country). Plans use only those sources, and a request for a country no
enabled source covers is answered with the reason and the nearest countries that are
covered, never with a silent switch to another country.
"""

from __future__ import annotations

from collections.abc import Sequence

from scout import countries
from scout.config import SOURCE_LABELS, ConfigError, SourceName, get_source_settings
from scout.sources import adzuna, jsearch

COVERAGE: dict[SourceName, frozenset[str] | None] = {
    "adzuna": adzuna.COUNTRIES,
    "jsearch": jsearch.COUNTRIES,
}
"""Each source's countries, as its module declares them; None means every known country."""

NEAREST = 3
"""Three alternatives: enough to find a neighbour, short enough to read as one question."""


def enabled() -> tuple[SourceName, ...]:
    """The sources SOURCES turns on; () when it is invalid (startup reports that)."""
    try:
        return get_source_settings().sources
    except ConfigError:
        return ()


def covers(source: SourceName, code: str) -> bool:
    covered = COVERAGE[source]
    return countries.known(code) and (covered is None or code in covered)


def sources_for(code: str | None, names: Sequence[SourceName] | None = None) -> list[SourceName]:
    """The enabled sources (in SOURCES order) that can search the country."""
    if code is None:
        return []
    return [name for name in (enabled() if names is None else names) if covers(name, code)]


def searchable(code: str | None, names: Sequence[SourceName] | None = None) -> bool:
    return bool(sources_for(code, names))


def searchable_countries(names: Sequence[SourceName] | None = None) -> list[str]:
    """Every known country at least one enabled source covers, by name."""
    found = [code for code in countries.codes() if searchable(code, names)]
    return sorted(found, key=countries.name)


def nearest_searchable(code: str | None, names: Sequence[SourceName] | None = None) -> list[str]:
    """The covered countries nearest an uncovered one (by rough centroid distance)."""
    return countries.nearest(code or "", searchable_countries(names), NEAREST)


def _listed(names: Sequence[SourceName]) -> str:
    return " and ".join(SOURCE_LABELS[name] for name in names)


def source_note(code: str, names: Sequence[SourceName] | None = None) -> str:
    """'Adzuna doesn't cover Sweden, so only JSearch is searched.' '' when every enabled
    source covers the country (nothing left out, nothing to say)."""
    active = enabled() if names is None else names
    using = sources_for(code, active)
    left_out = [name for name in active if name not in using]
    if not left_out or not using:
        return ""
    verb = "doesn't" if len(left_out) == 1 else "don't"
    return (
        f"{_listed(left_out)} {verb} cover {countries.in_sentence(code)}, so only "
        f"{_listed(using)} is searched."
    )


def _coverage(names: Sequence[SourceName]) -> str:
    """'Adzuna covers 19 countries' or 'Adzuna and Indeed cover 25 countries between them'."""
    count = len(searchable_countries(names))
    if len(names) == 1:
        return f"{_listed(names)}, our only source turned on, covers {count} countries"
    return f"{_listed(names)} cover {count} countries between them"


def why_not(code: str | None, place: str | None, names: Sequence[SourceName] | None = None) -> str:
    """Why a place can't be searched, in one plain sentence (no trailing question)."""
    active = enabled() if names is None else names
    if code is not None and countries.known(code):
        where = countries.in_sentence(code)
        return (
            f"We can't search {where} with our current sources: {_coverage(active)}, and "
            f"{where} isn't one of them."
        )
    return f"We can't search “{place}”: it isn't a country we know yet."
