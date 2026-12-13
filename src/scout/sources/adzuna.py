"""Adzuna: query keys, parsing and the guarded client behind the JobSource interface.

Why: Adzuna's free key allows 25 calls in total, so it is the scarcest source. Its pages hold
50 postings (the API maximum), its 'count' is the market total the brief quotes, and its
structured salaries are annual. Adzuna echoes the app id in redirect_url, so every response
is scrubbed before it is cached or recorded.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx
from tenacity.wait import wait_base

from scout.config import AdzunaSettings, SourceName, get_adzuna_settings
from scout.schemas import Posting
from scout.sources.base import (
    Country,
    SearchQuery,
    SourceError,
    SourceResult,
    TransientSourceError,
)
from scout.sources.guarded import Guard, GuardedClient, PageResult, Parsed, search_postings
from scout.sources.public import PublicLive, get_public_live
from scout.sources.store import FixtureStore, ResponseCache

BASE_URL = "https://api.adzuna.com/v1/api/jobs"
REQUEST_TIMEOUT_S = 10.0
"""Adzuna serves from its own index, so an answer slower than 10s is a fault to retry."""
CACHE_PATH = Path(".cache/adzuna.sqlite")
FIXTURES_DIR = Path("fixtures/live/adzuna")
"""Real recordings: gitignored, because Adzuna's data is not ours to publish."""
SYNTHETIC_FIXTURES_DIR = Path("tests/fixtures/adzuna")
"""Committed synthetic responses, so a fresh clone can replay the demo searches."""

RESULTS_PER_PAGE = 50
"""The API maximum: the fewest calls per posting."""
MAX_PAGES_PER_VARIANT = 2
"""With at most 3 title variants this matches the default per-run cap of 6 calls."""
SORT_BY = "relevance"
"""Pages are capped, so the best-matching postings matter more than the newest;
max_days_old already handles recency."""
PUBLISHER = "Adzuna"
COUNTRIES = frozenset(
    {"at", "au", "be", "br", "ca", "ch", "de", "es", "fr", "gb", "in", "it", "mx", "nl", "nz",
     "pl", "sg", "us", "za"}
)  # fmt: skip
"""The 19 country sites of the search endpoint: the enum of its {country} path parameter in
Adzuna's OpenAPI spec (developer.adzuna.com/swagger/spec/test2.json). Any other code 404s."""
REMOTE_KEYWORD = "remote"
"""Adzuna has no remote filter; its 'what' requires every word, so 'remote' keeps ads that
say so (and misses remote ads that never use the word: a stated limitation)."""


@dataclass(frozen=True)
class AdzunaQuery:
    """One page of one search. Normalised so equivalent queries share a cache key."""

    what: str
    where: str
    country: Country
    max_days_old: int
    page: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "what", " ".join(self.what.lower().split()))
        object.__setattr__(self, "where", " ".join(self.where.lower().split()))

    def params(self) -> dict[str, str | int]:
        """Request parameters without credentials. No 'where' searches the whole country."""
        return {
            "what": self.what,
            **({"where": self.where} if self.where else {}),
            "results_per_page": RESULTS_PER_PAGE,
            "max_days_old": self.max_days_old,
            "sort_by": SORT_BY,
            "content-type": "application/json",
        }

    def as_record(self) -> dict[str, Any]:
        """Everything that identifies the response; contains no secrets by construction."""
        return {"country": self.country, "page": self.page, **self.params()}

    @property
    def key(self) -> str:
        canonical = json.dumps(self.as_record(), sort_keys=True)
        return hashlib.sha256(canonical.encode()).hexdigest()[:16]

    @property
    def url(self) -> str:
        return f"{BASE_URL}/{self.country}/search/{self.page}"

    def describe(self) -> str:
        where = f"in {self.where}" if self.where else "country-wide"
        return f"'{self.what}' {where} ({self.country}) page {self.page}"


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------
_TAG = re.compile(r"<[^>]+>")


def _clean(text: object) -> str:
    """Adzuna wraps matched words in <strong> tags and HTML-escapes text."""
    return html.unescape(_TAG.sub("", str(text or ""))).strip()


def parse_posting(raw: dict[str, Any], matched_query: str) -> Posting:
    """Normalise one raw result. Raises KeyError/TypeError/ValueError if malformed.

    A posting without an id cannot be cited as evidence and one without a title cannot be
    judged relevant, so both are rejected rather than stored as "None" or "".
    """
    posting_id, title = str(raw["id"] or "").strip(), _clean(raw["title"])
    if not posting_id or not title:
        raise ValueError("posting has no id or no title")
    return Posting(
        id=posting_id,
        title=title,
        company=_clean((raw.get("company") or {}).get("display_name")) or None,
        location=_clean((raw.get("location") or {}).get("display_name")) or None,
        description=_clean(raw.get("description")),
        created=raw.get("created"),
        salary_min=raw.get("salary_min"),
        salary_max=raw.get("salary_max"),
        salary_is_predicted=raw.get("salary_is_predicted") or False,
        contract_time=raw.get("contract_time"),
        url=raw.get("redirect_url"),
        source="adzuna",
        publisher=PUBLISHER,
        matched_query=matched_query,
    )


def parse_postings(results: Sequence[Any], matched_query: str) -> tuple[list[Posting], int]:
    """Valid postings plus the number skipped as malformed."""
    postings: list[Posting] = []
    for raw in results:
        try:
            postings.append(parse_posting(raw, matched_query))
        # ValidationError is a ValueError: one malformed posting must not drop the page.
        except (KeyError, TypeError, AttributeError, ValueError):
            continue
    return postings, len(results) - len(postings)


def validated_body(data: object) -> dict[str, Any]:
    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        raise SourceError("Adzuna returned an unexpected response (no 'results' list).")
    return data


def _status_error(response: httpx.Response) -> SourceError:
    code = response.status_code
    if code in (401, 403):
        return SourceError(
            f"Adzuna rejected the credentials (HTTP {code}). "
            "Check ADZUNA_APP_ID and ADZUNA_APP_KEY in .env."
        )
    if code == 429 or code >= 500:
        return TransientSourceError(f"Adzuna returned HTTP {code}.")
    return SourceError(f"Adzuna returned HTTP {code}.")


def guard_for(settings: AdzunaSettings) -> Guard:
    return Guard(
        source="adzuna",
        label="Adzuna",
        mode=settings.adzuna_mode,
        mode_variable="ADZUNA_MODE",
        budget=settings.adzuna_call_budget,
        per_run_cap=settings.adzuna_max_calls_per_run,
        ttl_hours=settings.adzuna_cache_ttl_hours,
        secrets=tuple(settings.secrets),
        timeout_s=REQUEST_TIMEOUT_S,
    )


class AdzunaClient(GuardedClient[AdzunaQuery]):
    """Adzuna pages: 50 per page, at most 2 pages per title, keys as URL parameters."""

    page_size = RESULTS_PER_PAGE
    max_pages_per_variant = MAX_PAGES_PER_VARIANT

    def __init__(
        self,
        settings: AdzunaSettings,
        *,
        cache: ResponseCache,
        fixtures: FixtureStore,
        http: httpx.Client | None = None,
        wait: wait_base | None = None,
        public: PublicLive | None = None,
    ) -> None:
        super().__init__(
            guard_for(settings), cache=cache, fixtures=fixtures, http=http, wait=wait, public=public
        )
        self.settings = settings

    def page_query(
        self,
        variant: str,
        query: SearchQuery,
        page: int,
        previous: PageResult[AdzunaQuery] | None,
    ) -> AdzunaQuery:
        what = f"{variant} {REMOTE_KEYWORD}" if query.remote else variant
        where = "" if query.scope == "country" else query.location
        return AdzunaQuery(what, where, query.country, query.max_days_old, page)

    def parse(self, page: PageResult[AdzunaQuery], variant: str) -> Parsed:
        postings, malformed = parse_postings(page.body["results"] if page.body else [], variant)
        return Parsed(postings, malformed)

    def total(self, body: dict[str, Any]) -> int | None:
        return int(body.get("count") or 0)

    def _send(self, query: AdzunaQuery) -> httpx.Response:
        return self._http.get(
            query.url, params=self._auth_params(query), timeout=self.guard.timeout_s
        )

    def _validated(self, data: object) -> dict[str, Any]:
        return validated_body(data)

    def _status_error(self, response: httpx.Response) -> SourceError:
        return _status_error(response)

    def _auth_params(self, query: AdzunaQuery) -> dict[str, str | int]:
        settings = self.settings
        if settings.adzuna_app_id is None or settings.adzuna_app_key is None:
            raise SourceError("ADZUNA_APP_ID and ADZUNA_APP_KEY are required in live mode.")
        return {
            "app_id": settings.adzuna_app_id.get_secret_value(),
            "app_key": settings.adzuna_app_key.get_secret_value(),
            **query.params(),
        }


class AdzunaSource:
    """Adzuna behind the JobSource interface."""

    name: SourceName = "adzuna"
    label = "Adzuna"

    def __init__(self, client: AdzunaClient) -> None:
        self.client = client

    def search(self, query: SearchQuery) -> SourceResult:
        return search_postings(self.client, query)

    def live_calls_left(self, run_id: str) -> int | None:
        return self.client.live_calls_left(run_id)


@lru_cache(maxsize=1)
def get_adzuna_source() -> AdzunaSource:
    """Process-wide source built from settings (raises ConfigError if they are invalid)."""
    client = AdzunaClient(
        get_adzuna_settings(),
        cache=ResponseCache(CACHE_PATH, label="Adzuna"),
        fixtures=FixtureStore(FIXTURES_DIR, fallbacks=[SYNTHETIC_FIXTURES_DIR]),
        public=get_public_live(),
    )
    return AdzunaSource(client)
