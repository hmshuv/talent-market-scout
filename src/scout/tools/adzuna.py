"""Adzuna jobs API: query keys, the guarded client, the paging strategy and ``search_jobs``.

Why: Adzuna is the only data source and its free quota is tiny, so every request passes
guards from cheapest to most expensive: replay mode (fixtures only, no network), the response
cache, then the call budget (lifetime and per run) before each HTTP attempt, retries included.
Failures never raise into the graph: they come back as warnings next to whatever postings
were already fetched.
"""

from __future__ import annotations

import hashlib
import html
import json
import logging
import re
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal

import httpx
from langchain_core.tools import InjectedToolArg, tool
from pydantic import BaseModel, Field
from tenacity import Retrying, retry_if_exception, stop_after_attempt, wait_exponential
from tenacity.wait import wait_base

from scout.config import AdzunaSettings, get_adzuna_settings
from scout.schemas import Posting
from scout.tools.adzuna_store import (
    BudgetExceededError,
    FixtureError,
    FixtureStore,
    ResponseCache,
)

logger = logging.getLogger(__name__)

Country = Literal["in", "us", "gb"]
Source = Literal["live", "cache", "stale-cache", "fixture", "none"]

BASE_URL = "https://api.adzuna.com/v1/api/jobs"
CACHE_PATH = Path(".cache/adzuna.sqlite")
FIXTURES_DIR = Path("fixtures/adzuna")

RESULTS_PER_PAGE = 50
"""The API maximum: the fewest calls per posting."""
MAX_PAGES_PER_VARIANT = 2
"""With at most 3 title variants this matches the default per-run cap of 6 calls."""
SORT_BY = "relevance"
"""Pages are capped, so the best-matching postings matter more than the newest;
max_days_old already handles recency."""
REQUEST_TIMEOUT_S = 10.0
MAX_TRIES = 3
"""Per request, for 429/5xx/network errors. Every try is a live call and counts."""
REDACTED = "REDACTED"

PROCESS_RUN_ID = uuid.uuid4().hex
"""Default run id: one run per process. Long-lived hosts (Streamlit) pass the graph thread id."""


class AdzunaError(Exception):
    """A request that failed for a reason other than the call budget."""


class TransientAdzunaError(AdzunaError):
    """429 or 5xx: worth retrying."""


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
        """Request parameters without credentials."""
        return {
            "what": self.what,
            "where": self.where,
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
        return f"'{self.what}' in {self.where} ({self.country}) page {self.page}"


@dataclass(frozen=True)
class PageResult:
    """One page and where it came from; body is None when nothing could be served."""

    query: AdzunaQuery
    source: Source
    body: dict[str, Any] | None
    warning: str | None = None

    @property
    def results(self) -> list[dict[str, Any]]:
        return list(self.body["results"]) if self.body else []


class SearchResult(BaseModel):
    """What search_jobs returns to the fetch node."""

    postings: list[Posting] = Field(description="Deduplicated by Adzuna id.")
    total_available: dict[str, int] = Field(
        default_factory=dict, description="Adzuna's match count per title variant (page 1)."
    )
    queries_run: list[str] = Field(default_factory=list, description="One line per page.")
    found: dict[str, int | None] = Field(
        default_factory=dict,
        description="Postings per title variant across its pages; None if no page was served.",
    )
    raw_count: int = Field(0, description="Postings returned before dedupe, across all pages.")
    warnings: list[str] = Field(default_factory=list)
    live_calls: int = Field(0, description="Live API calls made by this search, retries included.")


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


def _validated_body(data: object) -> dict[str, Any]:
    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        raise AdzunaError("Adzuna returned an unexpected response (no 'results' list).")
    return data


def scrub(body: dict[str, Any], secrets: Sequence[str]) -> dict[str, Any]:
    """Remove credentials from a response: Adzuna echoes the app id in redirect_url."""
    text = json.dumps(body)
    for secret in secrets:
        if secret:
            text = text.replace(secret, REDACTED)
    return _validated_body(json.loads(text))


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------
class _RedactSecrets(logging.Filter):
    """httpx logs every request URL at INFO, and Adzuna takes its keys as URL parameters."""

    def __init__(self, secrets: Sequence[str]) -> None:
        super().__init__()
        self.secrets = [secret for secret in secrets if secret]

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        if any(secret in message for secret in self.secrets):
            for secret in self.secrets:
                message = message.replace(secret, REDACTED)
            record.msg, record.args = message, ()
        return True


def _redact_http_logs(secrets: Sequence[str]) -> None:
    """Install the redacting filter on httpx's logger once per distinct set of secrets."""
    http_logger = logging.getLogger("httpx")
    wanted = [secret for secret in secrets if secret]
    installed = [f for f in http_logger.filters if isinstance(f, _RedactSecrets)]
    if wanted and not any(f.secrets == wanted for f in installed):
        http_logger.addFilter(_RedactSecrets(wanted))


def _is_transient(exc: BaseException) -> bool:
    return isinstance(exc, TransientAdzunaError | httpx.TransportError)


def _status_error(response: httpx.Response) -> AdzunaError:
    code = response.status_code
    if code in (401, 403):
        return AdzunaError(
            f"Adzuna rejected the credentials (HTTP {code}). "
            "Check ADZUNA_APP_ID and ADZUNA_APP_KEY in .env."
        )
    if code == 429 or code >= 500:
        return TransientAdzunaError(f"Adzuna returned HTTP {code}.")
    return AdzunaError(f"Adzuna returned HTTP {code}.")


class AdzunaClient:
    """Serves pages from fixtures (replay) or cache-then-network (live), within budget."""

    def __init__(
        self,
        settings: AdzunaSettings,
        *,
        cache: ResponseCache,
        fixtures: FixtureStore,
        http: httpx.Client | None = None,
        wait: wait_base | None = None,
    ) -> None:
        self.settings = settings
        self.cache = cache
        self.fixtures = fixtures
        self._http = http or httpx.Client(timeout=REQUEST_TIMEOUT_S)
        self._wait = wait or wait_exponential(multiplier=1, max=8)
        _redact_http_logs(settings.secrets)

    @property
    def _ttl_s(self) -> float:
        return self.settings.adzuna_cache_ttl_hours * 3600

    def fetch_page(self, query: AdzunaQuery, run_id: str) -> PageResult:
        """Never raises: failures come back as a PageResult with a warning."""
        if self.settings.adzuna_mode == "replay":
            return self._from_fixture(query)
        cached = self.cache.get(query.key, max_age_s=self._ttl_s)
        if cached is not None:
            return PageResult(query, "cache", cached.body)
        try:
            return PageResult(query, "live", self._fetch_live(query, run_id))
        except BudgetExceededError as exc:
            return self._stale_or_nothing(query, str(exc))
        except (AdzunaError, httpx.HTTPError) as exc:
            retried = f" after {MAX_TRIES} tries" if _is_transient(exc) else ""
            reason = f"Adzuna request for {query.describe()} failed{retried}: {exc}"
            return self._stale_or_nothing(query, reason)

    def available_offline(self, query: AdzunaQuery) -> bool:
        """True if the page can be served without a live call."""
        if self.settings.adzuna_mode == "replay":
            return self.fixtures.exists(query.key)
        return self.cache.get(query.key, max_age_s=self._ttl_s) is not None

    def live_call_blocker(self, run_id: str) -> str | None:
        """Why a live call is not possible now (mode, budget or cap), or None."""
        if self.settings.adzuna_mode == "replay":
            return "ADZUNA_MODE=replay never calls the API."
        return self.cache.live_call_blocker(
            run_id, self.settings.adzuna_call_budget, self.settings.adzuna_max_calls_per_run
        )

    def live_calls_left(self, run_id: str) -> int | None:
        """Live calls this run may still make (the lower of budget and per-run cap).

        None in replay mode, where no live call is ever made. Shown to the model that plans
        the searches; the cap itself is still enforced before every request.
        """
        if self.settings.adzuna_mode == "replay":
            return None
        budget = self.cache.budget_status(self.settings.adzuna_call_budget).remaining
        per_run = self.settings.adzuna_max_calls_per_run - self.cache.run_calls(run_id)
        return max(0, min(budget, per_run))

    def _from_fixture(self, query: AdzunaQuery) -> PageResult:
        try:
            body = self.fixtures.load(query.key)
            if body is not None:
                return PageResult(query, "fixture", _validated_body(body))
        except (FixtureError, AdzunaError) as exc:
            return PageResult(query, "none", None, str(exc))
        path = self.fixtures.path_for(query.key)
        return PageResult(
            query,
            "none",
            None,
            f"No replay fixture for {query.describe()} ({path}). "
            "Record it once with ADZUNA_MODE=live.",
        )

    def _stale_or_nothing(self, query: AdzunaQuery, reason: str) -> PageResult:
        """When a live call is impossible, an expired cached copy beats no data."""
        stale = self.cache.get(query.key, max_age_s=None)
        if stale is None:
            return PageResult(query, "none", None, reason)
        when = stale.fetched_at.strftime("%Y-%m-%d")
        note = f"{reason} Served a cached copy of {query.describe()} from {when}."
        return PageResult(query, "stale-cache", stale.body, note)

    def _fetch_live(self, query: AdzunaQuery, run_id: str) -> dict[str, Any]:
        retrying = Retrying(
            stop=stop_after_attempt(MAX_TRIES),
            wait=self._wait,
            retry=retry_if_exception(_is_transient),
            reraise=True,
        )
        response: httpx.Response = retrying(self._send_once, query, run_id)
        try:
            data = response.json()
        except ValueError as exc:
            raise AdzunaError("Adzuna returned a body that is not valid JSON.") from exc
        body = scrub(_validated_body(data), self.settings.secrets)
        self.cache.put(query.key, query.as_record(), body)
        path = self.fixtures.save(query.key, query.as_record(), body, datetime.now(UTC))
        logger.info("Recorded fixture %s for %s", path, query.describe())
        return body

    def _send_once(self, query: AdzunaQuery, run_id: str) -> httpx.Response:
        """One HTTP attempt. The ledger entry is written first, so every attempt counts."""
        status = self.cache.reserve_call(
            run_id=run_id,
            key=query.key,
            query=query.as_record(),
            budget=self.settings.adzuna_call_budget,
            per_run_cap=self.settings.adzuna_max_calls_per_run,
        )
        try:
            response = self._http.get(query.url, params=self._auth_params(query))
        finally:
            logger.info(
                "Adzuna live call %d/%d for %s; %d remaining",
                status.used,
                status.budget,
                query.describe(),
                status.remaining,
            )
        if response.status_code >= 400:
            raise _status_error(response)
        return response

    def _auth_params(self, query: AdzunaQuery) -> dict[str, str | int]:
        settings = self.settings
        if settings.adzuna_app_id is None or settings.adzuna_app_key is None:
            raise AdzunaError("ADZUNA_APP_ID and ADZUNA_APP_KEY are required in live mode.")
        return {
            "app_id": settings.adzuna_app_id.get_secret_value(),
            "app_key": settings.adzuna_app_key.get_secret_value(),
            **query.params(),
        }


# ---------------------------------------------------------------------------
# Search strategy: page 1 of every variant, then page 2 only if needed and affordable
# ---------------------------------------------------------------------------
@dataclass
class _Collector:
    postings: dict[str, Posting] = field(default_factory=dict)
    totals: dict[str, int] = field(default_factory=dict)
    queries: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    found: dict[str, int | None] = field(default_factory=dict)
    raw_count: int = 0

    def add(self, page: PageResult, variant: str) -> None:
        postings, skipped = parse_postings(page.results, variant)
        self.raw_count += len(postings)
        if page.body is not None:
            self.found[variant] = (self.found.get(variant) or 0) + len(postings)
        else:
            self.found.setdefault(variant, None)
        for posting in postings:
            self.postings.setdefault(posting.id, posting)
        if page.body is not None and page.query.page == 1:
            self.totals[variant] = int(page.body.get("count") or 0)
        self.queries.append(f"{page.query.describe()}: {len(postings)} postings [{page.source}]")
        if page.warning:
            self.warnings.append(page.warning)
        if skipped:
            self.warnings.append(
                f"Skipped {skipped} malformed posting(s) from {page.query.describe()}."
            )

    def result(self, live_calls: int) -> SearchResult:
        return SearchResult(
            postings=list(self.postings.values()),
            total_available=self.totals,
            queries_run=self.queries,
            found=self.found,
            warnings=self.warnings,
            raw_count=self.raw_count,
            live_calls=live_calls,
        )


def search_postings(
    client: AdzunaClient,
    title_variants: Sequence[str],
    location: str,
    country: Country,
    max_days_old: int,
    target_postings: int,
    run_id: str,
) -> SearchResult:
    """Page 1 of every variant first; then page 2 of a variant only while the run is under
    target, that variant's page 1 was full, and page 2 is cached or a live call is allowed."""
    collected = _Collector()
    calls_before = client.cache.run_calls(run_id)
    first_pages: list[tuple[str, PageResult]] = []
    for variant in title_variants:
        page = client.fetch_page(AdzunaQuery(variant, location, country, max_days_old, 1), run_id)
        collected.add(page, variant)
        first_pages.append((variant, page))

    for variant, first in first_pages:
        if len(collected.postings) >= target_postings:
            break
        if len(first.results) < RESULTS_PER_PAGE:
            continue  # page 1 was the last page for this variant
        second = AdzunaQuery(variant, location, country, max_days_old, MAX_PAGES_PER_VARIANT)
        blocker = None if client.available_offline(second) else client.live_call_blocker(run_id)
        if blocker is not None:
            collected.warnings.append(f"Skipped {second.describe()}: {blocker}")
            continue
        collected.add(client.fetch_page(second, run_id), variant)
    return collected.result(live_calls=client.cache.run_calls(run_id) - calls_before)


@lru_cache(maxsize=1)
def get_adzuna_client() -> AdzunaClient:
    """Process-wide client built from settings (raises ConfigError if they are invalid)."""
    settings = get_adzuna_settings()
    return AdzunaClient(
        settings, cache=ResponseCache(CACHE_PATH), fixtures=FixtureStore(FIXTURES_DIR)
    )


@tool
def search_jobs(
    title_variants: list[str],
    location: str,
    country: Country,
    max_days_old: int = 30,
    target_postings: int = 100,
    run_id: Annotated[str, InjectedToolArg] = PROCESS_RUN_ID,
) -> SearchResult:
    """Search Adzuna job postings for up to 3 title variants in one location.

    Fetches page 1 (50 postings) per variant, then page 2 only while under target_postings
    and within the call budget. Never raises for API problems: see the result's warnings.
    """
    return search_postings(
        get_adzuna_client(),
        title_variants,
        location,
        country,
        max_days_old,
        target_postings,
        run_id,
    )
