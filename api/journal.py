"""SQLite event offsets let EventSource reconnect without repeating work or approvals."""

import json
import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from fastapi import HTTPException

LONGEST_WINDOW_S = 3600
"""Visits older than the longest window any limit uses are never counted again."""


class Journal:
    def __init__(self, path: Path, clock: Callable[[], float] = time.time):
        path.parent.mkdir(exist_ok=True, parents=True)
        self.path, self.clock = path, clock
        with self.db() as db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, owner TEXT, mode TEXT,
                state TEXT, pause TEXT, result TEXT);
            CREATE TABLE IF NOT EXISTS events(seq INTEGER PRIMARY KEY, job TEXT, data TEXT);
            CREATE INDEX IF NOT EXISTS history ON events(job,seq);
            CREATE TABLE IF NOT EXISTS visits(visitor TEXT, at REAL);
            """)
            # Only one web process owns the graph. Interrupted workers cannot finish after restart.
            for row in db.execute("SELECT id FROM jobs WHERE state='running'").fetchall():
                self._append(
                    db,
                    row[0],
                    {"type": "failed", "message": "Server restarted. Start a new search."},
                )
            db.execute("UPDATE jobs SET state='failed' WHERE state='running'")

    @contextmanager
    def db(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def limit(self, ip: str, limit: int = 30, window: float = 60) -> None:
        """Sliding window, with an atomic count and insertion across competing threads."""
        now = self.clock()
        with self.db() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("DELETE FROM visits WHERE at<=?", (now - LONGEST_WINDOW_S,))
            seen = db.execute(
                "SELECT COUNT(*) FROM visits WHERE visitor=? AND at>?", (ip, now - window)
            ).fetchone()[0]
            if seen >= limit:
                raise HTTPException(429, "Please wait a minute or open a recorded sample.")
            db.execute("INSERT INTO visits VALUES (?,?)", (ip, now))

    def forgive(self, ip: str) -> None:
        """Take back the visit limit() just counted: only failures count toward some limits."""
        with self.db() as db:
            db.execute(
                "DELETE FROM visits WHERE rowid=(SELECT MAX(rowid) FROM visits WHERE visitor=?)",
                (ip,),
            )

    def create(self, key: str, owner: str, mode: str, text: str) -> None:
        with self.db() as db:
            db.execute("INSERT INTO jobs VALUES (?,?,?,'running',NULL,NULL)", (key, owner, mode))

            self._append(db, key, {"type": "request", "text": text, "mode": mode})

    def get(self, key: str, owner: str) -> sqlite3.Row:
        with self.db() as db:
            row = db.execute(
                "SELECT *, (SELECT MAX(seq) FROM events WHERE job=jobs.id) AS cursor "
                "FROM jobs WHERE id=? AND owner=?",
                (key, owner),
            ).fetchone()
            if not row:
                raise HTTPException(404, "Search not found for this browser.")
            assert isinstance(row, sqlite3.Row)
            return row

    def claim(self, key: str, pause: str) -> None:
        with self.db() as db:
            updated = db.execute(
                "UPDATE jobs SET state='running',pause=NULL,result=NULL WHERE id=? "
                "AND state='pause' AND pause=?",
                (key, pause),
            )
            if not updated.rowcount:
                raise HTTPException(409, "This question has already been answered.")

    @staticmethod
    def _append(db: sqlite3.Connection, key: str, event: dict[str, Any]) -> None:
        db.execute("INSERT INTO events(job,data) VALUES (?,?)", (key, json.dumps(event)))

    def publish(
        self, key: str, event: dict[str, Any], result: dict[str, Any] | None = None
    ) -> None:
        with self.db() as db:
            self._append(db, key, event)
            if event["type"] in {"complete", "pause", "failed", "cancelled"}:
                db.execute(
                    "UPDATE jobs SET state=?,pause=?,result=? WHERE id=?",
                    (event["type"], event.get("id"), json.dumps(result), key),
                )

    def since(self, key: str, seq: int = 0) -> list[tuple[int, dict[str, Any]]]:
        with self.db() as db:
            return [
                (r[0], json.loads(r[1]))
                for r in db.execute(
                    "SELECT seq,data FROM events WHERE job=? AND seq>? ORDER BY seq", (key, seq)
                )
            ]
