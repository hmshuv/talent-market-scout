"""Remember which models have used up their quota, so calls skip them until it resets.

Why: once Gemini's free daily quota is spent, every call to that model fails with 429 until
midnight Pacific. Without memory, each call of each run would spend a round trip (plus the
SDK's retries) rediscovering that before moving down the chain. The ledger is sqlite, so
separate CLI runs and the web app's sessions share it.

Only a 429 that says when it ends trips the ledger: a per-day quota violation (reset at the
next midnight Pacific), or a Retry-After header or Google RetryInfo delay. Timeouts, 5xx and
a 429 with no reset information do not: the next call may well succeed.
"""

from __future__ import annotations

import logging
import re
import sqlite3
import threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime, time, timedelta, timezone, tzinfo
from functools import lru_cache
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

logger = logging.getLogger(__name__)

QUOTA_PATH = Path(".cache/model_quota.sqlite")
"""Next to the Adzuna and extraction caches; gitignored with the rest of .cache/."""

PER_DAY_MARKER = "PerDay"
"""Gemini names daily quotas e.g. 'GenerateRequestsPerDayPerProjectPerModel-FreeTier'."""

_DELAY = re.compile(r"^\s*(\d+(?:\.\d+)?)s?\s*$")
"""Retry-After seconds ('30') or Google's RetryInfo duration ('39s')."""

Clock = Callable[[], datetime]


def utc_now() -> datetime:
    return datetime.now(UTC)


@lru_cache(maxsize=1)
def pacific() -> tzinfo:
    """Gemini's daily quota resets at midnight Pacific time.

    Without a tz database (some slim containers), fixed UTC-8 is used: in summer that waits
    until 01:00 PDT, an hour longer than needed, never shorter.
    """
    try:
        return ZoneInfo("America/Los_Angeles")
    except ZoneInfoNotFoundError:
        return timezone(timedelta(hours=-8))


def next_pacific_midnight(now: datetime) -> datetime:
    local = now.astimezone(pacific())
    midnight = datetime.combine(local.date() + timedelta(days=1), time(0), tzinfo=pacific())
    return midnight.astimezone(UTC)


# ---------------------------------------------------------------------------
# Reading a provider error
# ---------------------------------------------------------------------------
def _causes(exc: BaseException) -> Iterator[BaseException]:
    """The exception and everything it was raised from: wrappers hide the SDK error."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def _status(error: BaseException) -> int | None:
    """openai/anthropic/groq errors carry status_code; google-genai errors carry code."""
    for attribute in ("status_code", "code"):
        value = getattr(error, attribute, None)
        if isinstance(value, int):
            return value
    return None


def _google_details(error: BaseException) -> list[Mapping[str, Any]]:
    """The google.rpc detail objects of a google-genai error, or [] for anything else."""
    details = getattr(error, "details", None)
    body = details.get("error", details) if isinstance(details, Mapping) else None
    found = body.get("details") if isinstance(body, Mapping) else None
    return [item for item in found if isinstance(item, Mapping)] if isinstance(found, list) else []


def _is_per_day(error: BaseException) -> bool:
    for detail in _google_details(error):
        for violation in detail.get("violations") or []:
            if PER_DAY_MARKER in str(violation.get("quotaId", "")):
                return True
    return False


def _delay_seconds(error: BaseException) -> float | None:
    """Retry-After header (openai/anthropic/groq), else Google's RetryInfo retryDelay."""
    headers = getattr(getattr(error, "response", None), "headers", None)
    candidates = [headers.get("retry-after")] if isinstance(headers, Mapping) else []
    candidates += [detail.get("retryDelay") for detail in _google_details(error)]
    for value in candidates:
        match = _DELAY.match(str(value)) if value is not None else None
        if match:
            return float(match.group(1))
    return None


@dataclass(frozen=True)
class Exhaustion:
    """Until when a model is out of quota, and which limit it hit, in plain words."""

    until: datetime
    reason: str

    def describe(self) -> str:
        return f"quota used up until {self.until:%d %b %Y %H:%M} UTC ({self.reason})"


def quota_reset(exc: BaseException, now: datetime) -> Exhaustion | None:
    """When a model may be tried again, if ``exc`` is a 429 that says; otherwise None."""
    for error in _causes(exc):
        if _status(error) != 429:
            continue
        if _is_per_day(error):
            return Exhaustion(next_pacific_midnight(now), "daily quota")
        delay = _delay_seconds(error)
        if delay is not None:
            return Exhaustion(now + timedelta(seconds=delay), f"rate limit, retry after {delay:g}s")
    return None


# ---------------------------------------------------------------------------
# The ledger
# ---------------------------------------------------------------------------


_SCHEMA = """
CREATE TABLE IF NOT EXISTS exhausted (
    model TEXT PRIMARY KEY,
    until REAL NOT NULL,
    reason TEXT NOT NULL
)
"""

_UPSERT = """
INSERT INTO exhausted (model, until, reason) VALUES (?, ?, ?)
ON CONFLICT(model) DO UPDATE SET until = excluded.until, reason = excluded.reason
WHERE excluded.until > exhausted.until
"""


class QuotaLedger:
    """Models out of quota and when each comes back. Thread-safe: one connection per call."""

    def __init__(self, path: Path, clock: Clock = utc_now) -> None:
        self.path = path
        self.clock = clock
        self._announced: set[tuple[str, str]] = set()
        self._lock = threading.Lock()

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.path)
        connection.execute(_SCHEMA)
        return connection

    def record(self, model: str, until: datetime, reason: str) -> None:
        """Keep the later reset if the model is already recorded."""
        with closing(self._connect()) as connection, connection:
            connection.execute(_UPSERT, (model, until.timestamp(), reason))

    def active(self) -> dict[str, Exhaustion]:
        """Every model still out of quota now."""
        now = self.clock().timestamp()
        with closing(self._connect()) as connection:
            rows = connection.execute(
                "SELECT model, until, reason FROM exhausted WHERE until > ?", (now,)
            ).fetchall()
        return {model: Exhaustion(datetime.fromtimestamp(t, UTC), why) for model, t, why in rows}

    def blocked(self, model: str) -> Exhaustion | None:
        return self.active().get(model)

    def first_notice(self, run_key: str, model: str) -> bool:
        """True the first time a run skips this model, so the skip is logged once per run."""
        with self._lock:
            if (run_key, model) in self._announced:
                return False
            self._announced.add((run_key, model))
            return True


@lru_cache(maxsize=1)
def get_quota_ledger() -> QuotaLedger:
    return QuotaLedger(QUOTA_PATH)
