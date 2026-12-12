"""The job source interface: what every source takes, returns and promises.

Why: the brief must not depend on one provider. Each source (Adzuna, JSearch) turns the same
query into Postings behind the same guards (replay or live, cache, call budget, per-run cap,
retries) and never raises for an API problem: failures come back as warnings in its result.
The fetch node only sees this interface, so adding a source changes no node.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from pydantic import BaseModel, Field

from scout.config import SourceName
from scout.schemas import Country, Posting, SearchScope

__all__ = ["Country", "JobSource", "SearchQuery", "SourceError", "SourceResult"]


class SourceError(Exception):
    """A request that failed for a reason other than the call budget."""


class TransientSourceError(SourceError):
    """429 or 5xx: worth retrying."""


@dataclass(frozen=True)
class SearchQuery:
    """One search, as the approved plan states it, for any source."""

    title_variants: tuple[str, ...]
    location: str
    country: Country
    max_days_old: int
    target_postings: int
    run_id: str
    scope: SearchScope = "city"
    """country: search the whole country (Adzuna gets no 'where'; JSearch '<title> in India')."""
    remote: bool = False
    """Remote jobs only: JSearch's work_from_home filter and 'remote' in Adzuna's keywords."""


class SourceResult(BaseModel):
    """What one source returns for one SearchQuery."""

    source: SourceName
    postings: list[Posting] = Field(default_factory=list, description="Deduplicated by id.")
    total_available: dict[str, int] = Field(
        default_factory=dict, description="The provider's match count per title variant, if any."
    )
    queries_run: list[str] = Field(default_factory=list, description="One line per page.")
    found: dict[str, int | None] = Field(
        default_factory=dict,
        description="Postings per title variant across its pages; None if no page was served.",
    )
    raw_count: int = Field(0, description="Postings returned before dedupe, across all pages.")
    warnings: list[str] = Field(default_factory=list)
    live_calls: int = Field(0, description="Live API calls made by this search, retries included.")
    unrecorded: bool = Field(
        False, description="Replay mode had no recording of any page: no API call was made."
    )

    @property
    def answered(self) -> bool:
        """True if at least one page was served (live, cache or fixture), even an empty one."""
        return any(count is not None for count in self.found.values())


class JobSource(Protocol):
    """A provider of job postings. Implementations must never raise for API problems."""

    name: SourceName
    label: str
    """How the brief names it, e.g. 'Adzuna'."""

    def search(self, query: SearchQuery) -> SourceResult: ...

    def live_calls_left(self, run_id: str) -> int | None:
        """Live requests this run may still make; None in replay mode."""
        ...
