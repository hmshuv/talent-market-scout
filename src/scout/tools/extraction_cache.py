"""sqlite cache of per-posting extractions, keyed by (posting id, prompt version, model).

Why: extraction is the only LLM step whose output feeds the numbers. Caching it makes a rerun
on the same postings give identical figures with zero extraction calls, and saves the free
model quota. What is stored is the model's raw item, before verify_extraction, so the checks
(and the warnings they produce) run again exactly as they did the first time. The prompt
version covers the prompt text, the output schema and the searched role and location, since
relevance is judged against the role; changing any of them makes old entries unreachable.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

from scout.prompts.analyse_batch import SYSTEM_PROMPT
from scout.schemas import BatchExtraction, PostingExtraction
from scout.tools.adzuna_store import SQLITE_TIMEOUT_S

CACHE_PATH = Path(".cache/extractions.sqlite")
_SCHEMA = """
CREATE TABLE IF NOT EXISTS extractions (
    posting_id     TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    model          TEXT NOT NULL,
    extraction     TEXT NOT NULL,
    created_at     REAL NOT NULL,
    PRIMARY KEY (posting_id, prompt_version, model)
);
"""


def prompt_version(role: str, location: str) -> str:
    """A short hash of everything that shapes an extraction besides the posting and model."""
    schema = json.dumps(BatchExtraction.model_json_schema(), sort_keys=True)
    context = [" ".join(text.split()).casefold() for text in (role, location)]
    parts = [SYSTEM_PROMPT, schema, *context]
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:16]


class ExtractionCache:
    """A connection per operation, so parallel analyse_batch branches can share it."""

    def __init__(self, path: Path = CACHE_PATH) -> None:
        self.path = path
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

    def get_many(
        self, posting_ids: Sequence[str], version: str, models: Sequence[str]
    ) -> dict[str, PostingExtraction]:
        """Cached items for these postings, preferring the earlier model in ``models``."""
        found: dict[str, PostingExtraction] = {}
        with self._connect() as conn:
            for model in models:
                for posting_id in posting_ids:
                    if posting_id in found:
                        continue
                    row = conn.execute(
                        "SELECT extraction FROM extractions WHERE posting_id = ? "
                        "AND prompt_version = ? AND model = ?",
                        (posting_id, version, model),
                    ).fetchone()
                    if row is not None:
                        found[posting_id] = PostingExtraction.model_validate_json(row[0])
        return found

    def put_many(self, items: Sequence[PostingExtraction], version: str, model: str) -> None:
        now = time.time()
        rows = [(i.posting_id, version, model, i.model_dump_json(), now) for i in items]
        with self._connect() as conn:
            conn.executemany("INSERT OR REPLACE INTO extractions VALUES (?, ?, ?, ?, ?)", rows)


@lru_cache(maxsize=1)
def get_extraction_cache() -> ExtractionCache:
    return ExtractionCache()
