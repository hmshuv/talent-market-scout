"""Persistence for Adzuna data: a sqlite response cache with a live-call ledger, and JSON fixtures.

Why: the free quota is tiny (25 calls in total), so every live response is kept twice. The
sqlite cache is local, fast and TTL-controlled; the JSON fixtures are committed so anyone can
replay a run with no key and no network. The ledger lives in the same database so the call
budget survives restarts. Callers must scrub secrets before anything reaches this module.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_SCHEMA = """
CREATE TABLE IF NOT EXISTS responses (
    key        TEXT PRIMARY KEY,
    query      TEXT NOT NULL,
    body       TEXT NOT NULL,
    fetched_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS live_calls (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    called_at REAL NOT NULL,
    run_id    TEXT NOT NULL,
    query_key TEXT NOT NULL,
    query     TEXT NOT NULL
);
"""

SQLITE_TIMEOUT_S = 10.0
"""How long to wait for a lock held by another process before failing."""


class BudgetExceededError(Exception):
    """A live call would exceed the lifetime budget or the per-run cap. Never retried."""


class FixtureError(Exception):
    """A fixture file exists but cannot be read as a recorded response."""


@dataclass(frozen=True)
class BudgetStatus:
    """Live calls used against the lifetime budget."""

    used: int
    budget: int

    @property
    def remaining(self) -> int:
        return max(self.budget - self.used, 0)


@dataclass(frozen=True)
class CachedResponse:
    body: dict[str, Any]
    fetched_at: datetime


@dataclass(frozen=True)
class LiveCall:
    called_at: datetime
    query: dict[str, Any]


def _utc(timestamp: float) -> datetime:
    return datetime.fromtimestamp(timestamp, tz=UTC)


class ResponseCache:
    """sqlite store for responses (keyed by query hash) and the ledger of live calls.

    A connection per operation keeps it safe across threads and processes; the budget check
    and the ledger insert share one IMMEDIATE transaction so two runs cannot both take the
    last call.
    """

    def __init__(self, path: Path, clock: Callable[[], float] = time.time) -> None:
        self.path = path
        self._clock = clock
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=SQLITE_TIMEOUT_S, isolation_level=None)
        try:
            yield conn
        finally:
            conn.close()

    def get(self, key: str, max_age_s: float | None) -> CachedResponse | None:
        """Cached body for key, or None if absent or older than max_age_s (None = any age)."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT body, fetched_at FROM responses WHERE key = ?", (key,)
            ).fetchone()
        if row is None:
            return None
        body, fetched_at = row
        if max_age_s is not None and self._clock() - fetched_at > max_age_s:
            return None
        return CachedResponse(json.loads(body), _utc(fetched_at))

    def put(self, key: str, query: dict[str, Any], body: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO responses (key, query, body, fetched_at) VALUES (?,?,?,?)",
                (key, json.dumps(query, sort_keys=True), json.dumps(body), self._clock()),
            )

    def reserve_call(
        self, *, run_id: str, key: str, query: dict[str, Any], budget: int, per_run_cap: int
    ) -> BudgetStatus:
        """Record one live call, or raise BudgetExceededError without recording it."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                blocker = _blocker(conn, run_id, budget, per_run_cap)
                if blocker is not None:
                    raise BudgetExceededError(blocker)
                conn.execute(
                    "INSERT INTO live_calls (called_at, run_id, query_key, query) VALUES (?,?,?,?)",
                    (self._clock(), run_id, key, json.dumps(query, sort_keys=True)),
                )
                used = _count(conn, "SELECT COUNT(*) FROM live_calls")
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                raise
        return BudgetStatus(used, budget)

    def live_call_blocker(self, run_id: str, budget: int, per_run_cap: int) -> str | None:
        """Why a live call would be refused right now, or None if it is allowed."""
        with self._connect() as conn:
            return _blocker(conn, run_id, budget, per_run_cap)

    def run_calls(self, run_id: str) -> int:
        """Live calls recorded for one run, retries included."""
        with self._connect() as conn:
            return _count(conn, "SELECT COUNT(*) FROM live_calls WHERE run_id = ?", run_id)

    def budget_status(self, budget: int) -> BudgetStatus:
        with self._connect() as conn:
            return BudgetStatus(_count(conn, "SELECT COUNT(*) FROM live_calls"), budget)

    def last_call(self) -> LiveCall | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT called_at, query FROM live_calls ORDER BY id DESC LIMIT 1"
            ).fetchone()
        return None if row is None else LiveCall(_utc(row[0]), json.loads(row[1]))


def _count(conn: sqlite3.Connection, sql: str, *params: object) -> int:
    return int(conn.execute(sql, params).fetchone()[0])


def _blocker(conn: sqlite3.Connection, run_id: str, budget: int, per_run_cap: int) -> str | None:
    used = _count(conn, "SELECT COUNT(*) FROM live_calls")
    if used >= budget:
        return f"Adzuna call budget reached ({used}/{budget}). Using cached data only."
    in_run = _count(conn, "SELECT COUNT(*) FROM live_calls WHERE run_id = ?", run_id)
    if in_run >= per_run_cap:
        return (
            f"Adzuna per-run call cap reached ({in_run}/{per_run_cap}). "
            "Using cached data only for the rest of this run."
        )
    return None


class FixtureStore:
    """Recorded Adzuna responses as reviewable JSON files, one per query hash."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def path_for(self, key: str) -> Path:
        return self.directory / f"{key}.json"

    def exists(self, key: str) -> bool:
        return self.path_for(key).is_file()

    def load(self, key: str) -> dict[str, Any] | None:
        """The recorded response body, None if no fixture, FixtureError if unreadable."""
        path = self.path_for(key)
        if not path.is_file():
            return None
        try:
            response = json.loads(path.read_text(encoding="utf-8"))["response"]
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise FixtureError(f"Replay fixture {path} is unreadable: {exc}") from exc
        if not isinstance(response, dict):
            raise FixtureError(f"Replay fixture {path} does not hold a response object.")
        return response

    def save(self, key: str, query: dict[str, Any], body: dict[str, Any], when: datetime) -> Path:
        """Write atomically (temp file + rename) so a crash never leaves half a fixture."""
        self.directory.mkdir(parents=True, exist_ok=True)
        record = {"query": query, "recorded_at": when.isoformat(), "response": body}
        path = self.path_for(key)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(record, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
        os.replace(tmp, path)
        return path
