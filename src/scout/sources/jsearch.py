"""JSearch (OpenWeb Ninja): Google for Jobs listings behind the JobSource interface.

Why a second source: Adzuna returns only a description snippet and few salaries. JSearch
returns the full description, the qualifications and responsibilities bullets, the publisher
(LinkedIn, Naukri, ...) and a structured salary with its period, so skills and pay rest on
more text. Only the search endpoint is ever called: the estimated-salary and company-salary
endpoints are off-the-shelf salary products, and every pay figure in the brief must come
from postings. Each 10-posting page is one request against a monthly budget.
"""

from __future__ import annotations

import hashlib
import html
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx
from tenacity.wait import wait_base

from scout.config import JSearchSettings, SourceName, get_jsearch_settings
from scout.schemas import ListedPeriod, Posting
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

SEARCH_URL = "https://api.openwebninja.com/jsearch/search-v2"
"""The only JSearch endpoint this project calls (see the module docstring)."""
CACHE_PATH = Path(".cache/jsearch.sqlite")
FIXTURES_DIR = Path("fixtures/live/jsearch")
SYNTHETIC_FIXTURES_DIR = Path("tests/fixtures/jsearch")

RESULTS_PER_PAGE = 10
"""Fixed by the API."""
REQUEST_TIMEOUT_S = 30.0
"""JSearch scrapes Google for Jobs per request: the first live page took over 10s (a timeout
that cost a credit) and its retry 2.2s, so 10s would spend credits on retries."""
DATE_POSTED = ((1, "today"), (3, "3days"), (7, "week"), (30, "month"))
"""The tightest JSearch window that covers max_days_old; longer windows ask for 'all' and
postings older than max_days_old are left out in code."""
PERIODS: dict[str, ListedPeriod] = {
    "YEAR": "annual",
    "MONTH": "monthly",
    "WEEK": "weekly",
    "DAY": "daily",
    "HOUR": "hourly",
}
CONTRACT_TIMES = {"FULLTIME": "full_time", "FULL-TIME": "full_time", "PARTTIME": "part_time"}
HIGHLIGHTS = ("Qualifications", "Responsibilities")
"""What the ad asks for and what the job does; 'Benefits' says nothing about skills."""
COUNTRIES: frozenset[str] | None = None
"""Any country: the search endpoint's `country` takes any ISO 3166-1 alpha-2 code (its docs
link the ISO list; it searches Google for Jobs). None means every country the scout knows."""
ID_PREFIX = "jsearch-"
"""Marks the source in every evidence id; Adzuna ids are bare numbers."""
ID_HEX_CHARS = 10
"""JSearch's job_id is ~400 characters of base64: the extraction model failed to echo one
back, and it filled the client's caveats. 10 hex characters of its sha256 are short, safe to
echo, and collide with odds of about 1 in 10^12 per pair."""


def posting_id(job_id: str) -> str:
    """The evidence id for a JSearch job: reproducible from the recorded job_id."""
    digest = hashlib.sha256(job_id.encode()).hexdigest()[:ID_HEX_CHARS]
    return f"{ID_PREFIX}{digest}"


def date_posted(max_days_old: int) -> str:
    return next((name for days, name in DATE_POSTED if max_days_old <= days), "all")


@dataclass(frozen=True)
class JSearchQuery:
    """One page of '<title> in <place>' (a city, a state, or the country's name for a
    country-wide search). The cursor addresses the page but is not its identity: the cache
    key is (text, country, date window, page, and the remote filter when set)."""

    text: str
    country: Country
    date_posted: str
    max_days_old: int
    page: int
    cursor: str | None = field(default=None, compare=False)
    remote: bool = False
    """JSearch's work_from_home filter. Part of the key only when set, so the recordings of
    on-site searches keep their keys."""

    def __post_init__(self) -> None:
        object.__setattr__(self, "text", " ".join(self.text.lower().split()))

    def params(self) -> dict[str, str | int]:
        params: dict[str, str | int] = {
            "query": self.text,
            "country": self.country,
            "date_posted": self.date_posted,
            "num_pages": 1,
        }
        params |= {"work_from_home": "true"} if self.remote else {}
        return params | ({"cursor": self.cursor} if self.cursor else {})

    def as_record(self) -> dict[str, Any]:
        record: dict[str, Any] = {
            "query": self.text,
            "country": self.country,
            "date_posted": self.date_posted,
            "page": self.page,
        }
        return record | ({"work_from_home": True} if self.remote else {})

    @property
    def key(self) -> str:
        canonical = json.dumps(self.as_record(), sort_keys=True)
        return hashlib.sha256(canonical.encode()).hexdigest()[:16]

    def describe(self) -> str:
        remote = ", remote" if self.remote else ""
        return f"'{self.text}' ({self.country}, {self.date_posted}{remote}) page {self.page}"


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------
def _text(value: object) -> str:
    return html.unescape(str(value or "")).strip()


def _created(raw: dict[str, Any]) -> datetime | None:
    stamp = raw.get("job_posted_at_timestamp")
    if isinstance(stamp, int | float) and stamp > 0:
        return datetime.fromtimestamp(stamp, tz=UTC)
    iso = raw.get("job_posted_at_datetime_utc")
    return datetime.fromisoformat(str(iso).replace("Z", "+00:00")) if iso else None


def _highlights(raw: dict[str, Any]) -> list[str]:
    found = raw.get("job_highlights") or {}
    bullets = [item for name in HIGHLIGHTS for item in (found.get(name) or [])]
    return [_text(item) for item in bullets if isinstance(item, str) and item.strip()]


def _salary(raw: dict[str, Any]) -> dict[str, Any]:
    """Min/max with their period; dropped when the period is unknown (it cannot be annualised)."""
    low, high = raw.get("job_min_salary"), raw.get("job_max_salary")
    period = PERIODS.get(str(raw.get("job_salary_period") or "").upper())
    if period is None or (low is None and high is None):
        return {}
    currency = raw.get("job_salary_currency")
    return {
        "salary_min": low,
        "salary_max": high,
        "salary_period": period,
        "salary_currency": str(currency).upper() if currency else None,
    }


def parse_job(raw: dict[str, Any], matched_query: str) -> Posting:
    """Normalise one raw job. Raises KeyError/TypeError/ValueError if malformed."""
    job_id, title = _text(raw["job_id"]), _text(raw["job_title"])
    if not job_id or not title:
        raise ValueError("job has no id or no title")
    place = [_text(raw.get(key)) for key in ("job_city", "job_state")]
    contract = str(raw.get("job_employment_type") or "").upper().replace(" ", "")
    return Posting(
        id=posting_id(job_id),
        title=title,
        company=_text(raw.get("employer_name")) or None,
        location=", ".join(part for part in place if part)
        or _text(raw.get("job_location"))
        or None,
        description=_text(raw.get("job_description")),
        highlights=_highlights(raw),
        full_text=True,
        created=_created(raw),
        contract_time=CONTRACT_TIMES.get(contract),
        url=raw.get("job_apply_link") or raw.get("job_google_link"),
        source="jsearch",
        publisher=_text(raw.get("job_publisher")) or None,
        matched_query=matched_query,
        **_salary(raw),
    )


def parse_jobs(jobs: list[Any], matched_query: str, max_days_old: int) -> Parsed:
    """Usable postings, malformed ones counted, and ones older than the window left out.

    Age is counted from the newest posting on the page, as the metrics count it, so a
    replayed recording keeps the same postings on any day.
    """
    parsed: list[Posting] = []
    malformed = 0
    for raw in jobs:
        try:
            parsed.append(parse_job(raw, matched_query))
        except (KeyError, TypeError, AttributeError, ValueError):
            malformed += 1
    dates = [p.created for p in parsed if p.created is not None]
    if not dates:
        return Parsed(parsed, malformed)
    oldest = max(dates) - timedelta(days=max_days_old)
    kept = [p for p in parsed if p.created is None or p.created >= oldest]
    return Parsed(kept, malformed, len(parsed) - len(kept))


def validated_body(data: object) -> dict[str, Any]:
    if isinstance(data, dict):
        payload = data.get("data")
        if isinstance(payload, dict) and isinstance(payload.get("jobs"), list):
            return data
    raise SourceError("JSearch returned an unexpected response (no 'data.jobs' list).")


def _status_error(response: httpx.Response) -> SourceError:
    code = response.status_code
    if code in (401, 403):
        return SourceError(
            f"JSearch rejected the API key (HTTP {code}). Check JSEARCH_API_KEY in .env."
        )
    if code == 429 or code >= 500:
        return TransientSourceError(f"JSearch returned HTTP {code}.")
    return SourceError(f"JSearch returned HTTP {code}.")


def guard_for(settings: JSearchSettings) -> Guard:
    return Guard(
        source="jsearch",
        label="JSearch",
        mode=settings.jsearch_mode,
        mode_variable="JSEARCH_MODE",
        budget=settings.jsearch_call_budget,
        per_run_cap=settings.jsearch_max_pages_per_run,
        ttl_hours=settings.jsearch_cache_ttl_hours,
        secrets=tuple(settings.secrets),
        timeout_s=REQUEST_TIMEOUT_S,
        reserved=settings.jsearch_reserved_credits,
    )


class JSearchClient(GuardedClient[JSearchQuery]):
    """JSearch pages: 10 per page, paged by cursor, key in the x-api-key header."""

    page_size = RESULTS_PER_PAGE

    def __init__(
        self,
        settings: JSearchSettings,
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
        self.max_pages_per_variant = settings.jsearch_max_pages_per_run

    def has_next(self, previous: PageResult[JSearchQuery], variant: str) -> bool:
        """JSearch can return eight or nine jobs with a valid continuation cursor."""
        return bool((previous.body or {}).get("data", {}).get("cursor"))

    def page_query(
        self,
        variant: str,
        query: SearchQuery,
        page: int,
        previous: PageResult[JSearchQuery] | None,
    ) -> JSearchQuery | None:
        cursor = None
        if previous is not None:
            cursor = (previous.body or {}).get("data", {}).get("cursor")
            if not cursor:
                return None  # the API says there is no next page
        return JSearchQuery(
            text=f"{variant} in {query.location}",
            country=query.country,
            date_posted=date_posted(query.max_days_old),
            max_days_old=query.max_days_old,
            page=page,
            cursor=cursor,
            remote=query.remote,
        )

    def parse(self, page: PageResult[JSearchQuery], variant: str) -> Parsed:
        jobs = page.body["data"]["jobs"] if page.body else []
        return parse_jobs(jobs, variant, page.query.max_days_old)

    def total(self, body: dict[str, Any]) -> int | None:
        return None  # JSearch reports no market total

    def _send(self, query: JSearchQuery) -> httpx.Response:
        key = self.settings.jsearch_api_key
        if key is None:
            raise SourceError("JSEARCH_API_KEY is required in live mode.")
        headers = {"x-api-key": key.get_secret_value()}
        return self._http.get(
            SEARCH_URL, params=query.params(), headers=headers, timeout=self.guard.timeout_s
        )

    def _validated(self, data: object) -> dict[str, Any]:
        return validated_body(data)

    def _status_error(self, response: httpx.Response) -> SourceError:
        return _status_error(response)


class JSearchSource:
    """JSearch behind the JobSource interface."""

    name: SourceName = "jsearch"
    label = "JSearch"

    def __init__(self, client: JSearchClient) -> None:
        self.client = client

    def search(self, query: SearchQuery) -> SourceResult:
        return search_postings(self.client, query)

    def live_calls_left(self, run_id: str) -> int | None:
        return self.client.live_calls_left(run_id)


@lru_cache(maxsize=1)
def get_jsearch_source() -> JSearchSource:
    """Process-wide source built from settings (raises ConfigError if they are invalid)."""
    client = JSearchClient(
        get_jsearch_settings(),
        cache=ResponseCache(CACHE_PATH, label="JSearch", window="month"),
        fixtures=FixtureStore(FIXTURES_DIR, fallbacks=[SYNTHETIC_FIXTURES_DIR]),
        public=get_public_live(),
    )
    return JSearchSource(client)
