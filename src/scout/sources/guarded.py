"""The guarded client every source shares, and the paging strategy.

Why: every free job API has a tiny quota, so each request passes the same guards, cheapest
first: replay mode (fixtures only, no network), the response cache, then the call budget
(lifetime or monthly) and the per-run cap before each HTTP attempt, retries included. A
source supplies only what differs: how a page is addressed, sent, validated and parsed.
Failures never raise: they come back as warnings next to whatever was already fetched.
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from collections.abc import Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Generic, Literal, NamedTuple, Protocol, TypeVar

import httpx
from tenacity import Retrying, retry_if_exception, stop_after_attempt, wait_exponential
from tenacity.wait import wait_base

from scout.config import SourceMode, SourceName
from scout.schemas import Posting
from scout.sources.base import (
    SearchQuery,
    SourceError,
    SourceResult,
    TransientSourceError,
)
from scout.sources.public import PublicLive
from scout.sources.store import BudgetExceededError, FixtureError, FixtureStore, ResponseCache
from scout.trace import emit, timed

logger = logging.getLogger(__name__)

# A web request can only enable JSearch. Never mutate process-wide settings between users.
web_mode: ContextVar[SourceMode | None] = ContextVar("web_mode", default=None)
"""The web app's mode for this run. Its live runs serve a real recording before calling the
API: a search someone already ran shows that data, and only a new one spends a credit."""

Served = Literal["live", "cache", "stale-cache", "fixture", "unrecorded", "none"]
"""unrecorded: replay mode had no recording of the page, so no API call was made at all."""

MAX_TRIES = 3
"""Per request, for 429/5xx/network errors. Every try is a live call and counts."""
REDACTED = "REDACTED"


class PageQuery(Protocol):
    """One page of one search, identified by a hash of everything but credentials."""

    @property
    def page(self) -> int: ...

    @property
    def key(self) -> str: ...

    def as_record(self) -> dict[str, Any]: ...

    def describe(self) -> str: ...


Q = TypeVar("Q", bound=PageQuery)


@dataclass(frozen=True)
class Guard:
    """A source's limits, from its settings."""

    source: SourceName
    label: str
    mode: SourceMode
    mode_variable: str
    """The env variable that sets the mode, named in messages (e.g. ADZUNA_MODE)."""
    budget: int
    per_run_cap: int
    ttl_hours: float
    secrets: tuple[str, ...]
    timeout_s: float
    """Per HTTP attempt. A timeout spends a call and retries, so it is set from the source's
    measured latency, not a common default."""
    reserved: int = 0
    """Budget a visitor's run may never spend (JSEARCH_RESERVED_CREDITS); the owner may."""


@dataclass(frozen=True)
class PageResult(Generic[Q]):
    """One page and where it came from; body is None when nothing could be served."""

    query: Q
    served: Served
    body: dict[str, Any] | None
    warning: str | None = None


class Parsed(NamedTuple):
    """A served page after parsing: usable postings and what was left out, by reason."""

    postings: list[Posting]
    malformed: int = 0
    too_old: int = 0
    """Outside the plan's max_days_old: a source whose date filter is coarser (JSearch)."""

    @property
    def results(self) -> int:
        """Everything the page held: a full page means more may follow."""
        return len(self.postings) + self.malformed + self.too_old


def scrub(body: dict[str, Any], secrets: Sequence[str]) -> dict[str, Any]:
    """Remove credentials from a response before it is cached or recorded."""
    text = json.dumps(body)
    for secret in secrets:
        if secret:
            text = text.replace(secret, REDACTED)
    result: dict[str, Any] = json.loads(text)
    return result


class _RedactSecrets(logging.Filter):
    """httpx logs every request URL at INFO, and some APIs take keys as URL parameters."""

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


def is_transient(exc: BaseException) -> bool:
    return isinstance(exc, TransientSourceError | httpx.TransportError)


class GuardedClient(ABC, Generic[Q]):
    """Serves pages from fixtures (replay) or cache-then-network (live), within budget."""

    page_size: int
    """Postings on a full page: a shorter page is the last one."""
    max_pages_per_variant: int

    def __init__(
        self,
        guard: Guard,
        *,
        cache: ResponseCache,
        fixtures: FixtureStore,
        http: httpx.Client | None = None,
        wait: wait_base | None = None,
        public: PublicLive | None = None,
    ) -> None:
        self.guard = guard
        self.cache = cache
        self.fixtures = fixtures
        self.public = public
        """Visitor caps (sources/public.py); None means the owner's limits only."""
        self._http = http or httpx.Client(timeout=guard.timeout_s)
        self._wait = wait or wait_exponential(multiplier=1, max=8)
        _redact_http_logs(guard.secrets)

    # -- what a source supplies ------------------------------------------------
    @abstractmethod
    def page_query(
        self, variant: str, query: SearchQuery, page: int, previous: PageResult[Q] | None
    ) -> Q | None:
        """Page ``page`` of one variant; None if it cannot be addressed (e.g. no cursor)."""

    @abstractmethod
    def parse(self, page: PageResult[Q], variant: str) -> Parsed:
        """The usable postings of a served page, and what was left out."""

    @abstractmethod
    def total(self, body: dict[str, Any]) -> int | None:
        """The provider's own match count for the search, if it reports one."""

    @abstractmethod
    def _send(self, query: Q) -> httpx.Response:
        """One authenticated HTTP request."""

    @abstractmethod
    def _validated(self, data: object) -> dict[str, Any]:
        """The body if it has the expected shape; SourceError otherwise."""

    @abstractmethod
    def _status_error(self, response: httpx.Response) -> SourceError:
        """The error for an HTTP status >= 400 (TransientSourceError if worth retrying)."""

    # -- guards ----------------------------------------------------------------
    @property
    def _ttl_s(self) -> float:
        return self.guard.ttl_hours * 3600

    def fetch_page(self, query: Q, run_id: str) -> PageResult[Q]:
        """Never raises: failures come back as a PageResult with a warning."""
        if self.mode == "replay":
            return self._from_fixture(query)
        if (recorded := self._recording_first(query)) is not None:
            return PageResult(query, "fixture", recorded)
        cached = self.cache.get(query.key, max_age_s=self._ttl_s)
        if cached is not None:
            return PageResult(query, "cache", cached.body)
        if (refused := self._public_blocker(run_id)) is not None:
            return self._recorded_instead(query, refused)
        try:
            return PageResult(query, "live", self._fetch_live(query, run_id))
        except BudgetExceededError as exc:
            return self._stale_or_nothing(query, str(exc))
        except (SourceError, httpx.HTTPError) as exc:
            retried = f" after {MAX_TRIES} tries" if is_transient(exc) else ""
            reason = f"{self.guard.label} request for {query.describe()} failed{retried}: {exc}"
            return self._stale_or_nothing(query, reason)

    def _recording_first(self, query: Q) -> dict[str, Any] | None:
        """A web live run's real recording of the page (never a synthetic fixture), or None.
        An unreadable recording is skipped: the live call can still answer."""
        if web_mode.get() != "live":
            return None
        try:
            body = self.fixtures.load(query.key, recorded_only=True)
            return None if body is None else self._validated(body)
        except (FixtureError, SourceError) as exc:
            logger.warning("Skipping the recording of %s: %s", query.describe(), exc)
            return None

    @property
    def mode(self) -> SourceMode:
        requested = web_mode.get()
        if requested is None:
            return self.guard.mode
        return requested if self.guard.source == "jsearch" else "replay"

    def has_next(self, previous: PageResult[Q], variant: str) -> bool:
        """Offset pagination ends on a short page. Cursor sources override this."""
        return previous.body is not None and self.parse(previous, variant).results >= self.page_size

    def available_offline(self, query: Q) -> bool:
        """True if the page can be served without a live call."""
        if self.mode == "replay":
            return self.fixtures.exists(query.key)
        if self._recording_first(query) is not None:
            return True
        return self.cache.get(query.key, max_age_s=self._ttl_s) is not None

    def live_call_blocker(self, run_id: str) -> str | None:
        """Why a live call is not possible now (mode, budget or cap), or None."""
        if self.mode == "replay":
            return f"{self.guard.mode_variable}=replay never calls the API."
        if (refused := self._public_blocker(run_id)) is not None:
            return refused
        return self.cache.live_call_blocker(run_id, self.budget, self.per_run_cap)

    def _public_blocker(self, run_id: str) -> str | None:
        if self.public is None:
            return None
        return self.public.blocker(self.guard.source, self.guard.label, run_id)

    @property
    def budget(self) -> int:
        """The calls this process may spend: a visitor's runs leave the reserve untouched."""
        reserved = self.guard.reserved if self.public is not None else 0
        return max(0, self.guard.budget - reserved)

    @property
    def per_run_cap(self) -> int:
        if self.public is None:
            return self.guard.per_run_cap
        return min(self.guard.per_run_cap, self.public.max_pages_per_run)

    def live_calls_left(self, run_id: str) -> int | None:
        """Live calls this run may still make (the lower of budget and per-run cap).

        None in replay mode, where no live call is ever made. Shown to the model that plans
        the searches; the cap itself is still enforced before every request.
        """
        if self.mode == "replay":
            return None
        if self._public_blocker(run_id) is not None:
            return 0
        budget = self.cache.budget_status(self.budget).remaining
        per_run = self.per_run_cap - self.cache.run_calls(run_id)
        return max(0, min(budget, per_run))

    def _from_fixture(self, query: Q) -> PageResult[Q]:
        try:
            body = self.fixtures.load(query.key)
            if body is not None:
                return PageResult(query, "fixture", self._validated(body))
        except (FixtureError, SourceError) as exc:
            return PageResult(query, "none", None, str(exc))
        path = self.fixtures.path_for(query.key)
        note = (
            f"No replay fixture for {self.guard.label} {query.describe()} ({path}). "
            f"Record it once with {self.guard.mode_variable}=live."
        )
        return PageResult(query, "unrecorded", None, note)

    def _recorded_instead(self, query: Q, reason: str) -> PageResult[Q]:
        """A visitor's run without a live permit: the recording if there is one (as replay
        would serve it), else a cached copy, else nothing; never a call."""
        recorded = self._from_fixture(query)
        if recorded.body is not None:
            return PageResult(query, "fixture", recorded.body, reason)
        return self._stale_or_nothing(query, reason)

    def _stale_or_nothing(self, query: Q, reason: str) -> PageResult[Q]:
        """When a live call is impossible, an expired cached copy beats no data."""
        stale = self.cache.get(query.key, max_age_s=None)
        if stale is None:
            return PageResult(query, "none", None, reason)
        when = stale.fetched_at.strftime("%Y-%m-%d")
        note = f"{reason} Served a cached copy of {query.describe()} from {when}."
        return PageResult(query, "stale-cache", stale.body, note)

    def _fetch_live(self, query: Q, run_id: str) -> dict[str, Any]:
        retrying = Retrying(
            stop=stop_after_attempt(MAX_TRIES),
            wait=self._wait,
            before_sleep=lambda s: emit(
                "retry", f"{self.guard.label} retry", attempt=s.attempt_number + 1
            ),
            retry=retry_if_exception(is_transient),
            reraise=True,
        )
        response: httpx.Response = retrying(self._send_once, query, run_id)
        try:
            data = response.json()
        except ValueError as exc:
            message = f"{self.guard.label} returned a body that is not valid JSON."
            raise SourceError(message) from exc
        body = self._validated(scrub(self._validated(data), self.guard.secrets))
        self.cache.put(query.key, query.as_record(), body)
        path = self.fixtures.save(query.key, query.as_record(), body, datetime.now(UTC))
        logger.info("Recorded fixture %s for %s", path, query.describe())
        return body

    def _send_once(self, query: Q, run_id: str) -> httpx.Response:
        """One HTTP attempt. The ledger entry is written first, so every attempt counts."""
        status = self.cache.reserve_call(
            run_id=run_id,
            key=query.key,
            query=query.as_record(),
            budget=self.budget,
            per_run_cap=self.per_run_cap,
        )
        try:
            with timed(
                "credit",
                f"{self.guard.label} request",
                source=self.guard.source,
                credits=1,
                remaining=status.remaining,
            ):
                response = self._send(query)
        finally:
            logger.info(
                "%s live call %d/%d for %s; %d remaining",
                self.guard.label,
                status.used,
                status.budget,
                query.describe(),
                status.remaining,
            )
        if response.status_code >= 400:
            raise self._status_error(response)
        return response


# ---------------------------------------------------------------------------
# Paging: page 1 of every variant, then later pages only while needed and affordable
# ---------------------------------------------------------------------------
@dataclass
class _Collector:
    source: SourceName
    postings: dict[str, Posting] = field(default_factory=dict)
    totals: dict[str, int] = field(default_factory=dict)
    queries: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    found: dict[str, int | None] = field(default_factory=dict)
    raw_count: int = 0
    served: list[Served] = field(default_factory=list)

    def add(self, page: PageResult[Any], parsed: Parsed, variant: str) -> None:
        postings = parsed.postings
        self.raw_count += len(postings)
        self.served.append(page.served)
        if page.body is not None:
            self.found[variant] = (self.found.get(variant) or 0) + len(postings)
        else:
            self.found.setdefault(variant, None)
        for posting in postings:
            self.postings.setdefault(posting.id, posting)
        self.queries.append(f"{page.query.describe()}: {len(postings)} postings [{page.served}]")
        if page.warning:
            self.warnings.append(page.warning)
        if parsed.malformed:
            self.warnings.append(
                f"Skipped {parsed.malformed} malformed posting(s) from {page.query.describe()}."
            )
        if parsed.too_old:
            self.warnings.append(
                f"Left out {parsed.too_old} posting(s) older than the plan's window from "
                f"{page.query.describe()}."
            )

    def result(self, live_calls: int) -> SourceResult:
        return SourceResult(
            source=self.source,
            postings=list(self.postings.values()),
            total_available=self.totals,
            queries_run=self.queries,
            found=self.found,
            warnings=self.warnings,
            raw_count=self.raw_count,
            live_calls=live_calls,
            unrecorded=bool(self.served) and set(self.served) == {"unrecorded"},
        )


def _fetch(
    client: GuardedClient[Q], query: Q, variant: str, run_id: str, collected: _Collector
) -> PageResult[Q]:
    page = client.fetch_page(query, run_id)
    emit(
        "cache",
        f"{client.guard.label} page {query.page}: {page.served}",
        cache=client.guard.source,
        served=page.served,
        key=query.key,
        hit=page.served in ("cache", "fixture", "stale-cache"),
    )
    collected.add(page, client.parse(page, variant) if page.body else Parsed([]), variant)
    if page.body is not None and query.page == 1:
        total = client.total(page.body)
        if total is not None:
            collected.totals[variant] = total
    return page


def search_postings(client: GuardedClient[Any], query: SearchQuery) -> SourceResult:
    """Page 1 of every variant first; then each further page of a variant only while the run
    is under target, the provider indicates another page, and the page is cached or a live call
    is allowed. Breadth first, so every title is represented before any is deepened. A variant
    a web live run opened from a recording follows only recorded or cached pages: a search
    someone already ran costs no credit, even when the provider has more pages."""
    collected = _Collector(client.guard.source)
    calls_before = client.cache.run_calls(query.run_id)
    last: dict[str, PageResult[Any]] = {}
    for variant in query.title_variants:
        first = client.page_query(variant, query, 1, None)
        if first is not None:
            last[variant] = _fetch(client, first, variant, query.run_id, collected)
    for page in range(2, client.max_pages_per_variant + 1):
        for variant, previous in list(last.items()):
            if len(collected.postings) >= query.target_postings:
                break
            if not client.has_next(previous, variant):
                del last[variant]  # the previous page was the last one for this variant
                continue
            following = client.page_query(variant, query, page, previous)
            if following is None:
                del last[variant]
                continue
            offline = client.available_offline(following)
            if previous.served == "fixture" and client.mode == "live" and not offline:
                del last[variant]  # a recorded search stays recorded: no live call past it
                continue
            blocker = None if offline else client.live_call_blocker(query.run_id)
            if blocker is not None:
                collected.warnings.append(f"Skipped {following.describe()}: {blocker}")
                del last[variant]
                continue
            last[variant] = _fetch(client, following, variant, query.run_id, collected)
    return collected.result(live_calls=client.cache.run_calls(query.run_id) - calls_before)
