"""Capped live mode for visitors: a run may call a job API live only with a permit.

Why permits, enforced in the guarded client rather than the UI: the replay/live switch is
process-wide (sources read their mode from the environment), so a check in the page could be
skipped by any session that flips it. Here every live call outside OWNER_MODE needs a permit
for its run id, issued from a sqlite ledger that caps runs per UTC day and per visitor IP per
hour. sqlite, because the caps must hold across sessions and restarts; the clock is
injectable, so tests can move time instead of waiting for it.

What a permit run still faces (guarded.py): only PUBLIC_LIVE_SOURCES go live (never Adzuna),
at most PUBLIC_LIVE_MAX_PAGES_PER_RUN pages, and never the source's reserved credits.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path

from scout.config import PublicLiveSettings, SourceName, get_public_live_settings

LEDGER_PATH = Path(".cache/public_live.sqlite")
owner_run: ContextVar[bool] = ContextVar("owner_run", default=False)
"""True while the web app runs a search for the owner's browser (api/owner.py): OWNER_MODE
for that run only, since the environment switch would lift the caps for every visitor."""
HOUR = timedelta(hours=1)
Clock = Callable[[], datetime]


def _utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class Refusal:
    """Why a visitor's live run was not started, in words for the visitor."""

    reason: str
    message: str


class PermitLedger:
    """Live-run permits: one row per admitted run, with the visitor's IP and the time."""

    def __init__(self, path: Path = LEDGER_PATH, clock: Clock = _utc_now) -> None:
        self.path = path
        self._clock = clock
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS permits "
                "(run_id TEXT PRIMARY KEY, ip TEXT NOT NULL, issued_at REAL NOT NULL)"
            )

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        try:
            yield conn
        finally:
            conn.close()

    def admit(self, run_id: str, ip: str, caps: PublicLiveSettings) -> Refusal | None:
        """Issue a permit for run_id, or say which cap refuses it. Atomic across processes:
        the count and the insert share one write transaction."""
        now = self._clock()
        day_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                refusal = _refusal(conn, ip, now, day_start, caps)
                if refusal is None:
                    conn.execute(
                        "INSERT OR IGNORE INTO permits VALUES (?, ?, ?)",
                        (run_id, ip, now.timestamp()),
                    )
                conn.execute("COMMIT")
            except sqlite3.Error:
                conn.execute("ROLLBACK")
                raise
        return refusal

    def has_permit(self, run_id: str) -> bool:
        with self._connect() as conn:
            row = conn.execute("SELECT 1 FROM permits WHERE run_id = ?", (run_id,)).fetchone()
        return row is not None

    def runs_today(self) -> int:
        now = self._clock()
        day_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        with self._connect() as conn:
            return _since(conn, day_start)


def _since(conn: sqlite3.Connection, start: datetime, ip: str | None = None) -> int:
    sql = "SELECT COUNT(*) FROM permits WHERE issued_at >= ?"
    params: tuple[object, ...] = (start.timestamp(),)
    if ip is not None:
        sql, params = f"{sql} AND ip = ?", (*params, ip)
    return int(conn.execute(sql, params).fetchone()[0])


def _refusal(
    conn: sqlite3.Connection, ip: str, now: datetime, day_start: datetime, caps: PublicLiveSettings
) -> Refusal | None:
    if _since(conn, day_start) >= caps.public_live_max_runs_per_day:
        return Refusal(
            "daily",
            f"Today's {caps.public_live_max_runs_per_day} live searches on this demo are used "
            "up (the count resets at midnight UTC). The recorded searches below replay "
            "instantly and spend nothing.",
        )
    if _since(conn, now - HOUR, ip) >= caps.public_live_per_ip_per_hour:
        return Refusal(
            "per_ip",
            f"This demo allows {caps.public_live_per_ip_per_hour} live search per visitor per "
            "hour, and yours is used. Try a recorded search below, or come back in an hour.",
        )
    return None


@dataclass(frozen=True)
class PublicLive:
    """The visitor caps a guarded client enforces; None of this exists in OWNER_MODE."""

    sources: frozenset[SourceName]
    max_pages_per_run: int
    ledger: PermitLedger

    def blocker(self, source: SourceName, label: str, run_id: str) -> str | None:
        """Why this run may not call source live, or None."""
        if source not in self.sources:
            return f"{label} is never called live on the public app; recorded data only."
        if not self.ledger.has_permit(run_id):
            return f"This run has no live permit, so {label} served recorded data only."
        return None


@lru_cache(maxsize=1)
def get_public_live() -> PublicLive | None:
    """The process's visitor caps, or None in OWNER_MODE. Raises ConfigError."""
    settings = get_public_live_settings()
    if settings.owner_mode:
        return None
    return PublicLive(
        sources=frozenset(settings.public_live_sources),
        max_pages_per_run=settings.public_live_max_pages_per_run,
        ledger=PermitLedger(),
    )


def admit_live_run(run_id: str, ip: str) -> Refusal | None:
    """Admit a live run for a visitor (None: admitted, or no caps in OWNER_MODE)."""
    public = get_public_live()
    if public is None:
        return None
    return public.ledger.admit(run_id, ip, get_public_live_settings())
