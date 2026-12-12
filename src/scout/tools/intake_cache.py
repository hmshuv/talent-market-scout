"""Cache validated model output before applying mutable user defaults."""

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from functools import cache
from hashlib import sha256
from pathlib import Path

from scout.knowledge import ROOT, normal
from scout.prompts.intake import SYSTEM_PROMPT
from scout.schemas import QA, ClarityAssessment


@cache
def version() -> str:
    """Bump automatically when vocabulary, instructions or response schema change."""
    content = [SYSTEM_PROMPT, json.dumps(ClarityAssessment.model_json_schema(), sort_keys=True)]
    content.extend(p.read_text() for p in sorted(ROOT.glob("*.json")))
    return sha256("\n".join(content).encode()).hexdigest()


def key(text: str, answers: list[QA], user: str) -> str:
    # Include the question: "yes" can mean different things after different prompts.
    history = [(a.about, normal(a.question), normal(a.answer)) for a in answers]
    payload = json.dumps([version(), user, normal(text), history])
    return sha256(payload.encode()).hexdigest()


@contextmanager
def database() -> Iterator[sqlite3.Connection]:
    path = Path(".cache/intake.sqlite")
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    try:
        with db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS parses (id TEXT PRIMARY KEY, body TEXT NOT NULL)"
            )
            yield db
    finally:
        db.close()


def lookup(identity: str, save: ClarityAssessment | None = None) -> ClarityAssessment | None:
    """First committed response wins even when concurrent requests miss together."""
    with database() as db:
        if save is not None:
            db.execute(
                "INSERT OR IGNORE INTO parses VALUES (?,?)", (identity, save.model_dump_json())
            )
        row = db.execute("SELECT body FROM parses WHERE id=?", (identity,)).fetchone()
        if not row:
            return None
        try:
            return ClarityAssessment.model_validate_json(row[0])
        except ValueError:
            db.execute("DELETE FROM parses WHERE id=?", (identity,))
            return None
