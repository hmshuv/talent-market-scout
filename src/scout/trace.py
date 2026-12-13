"""Structured diagnostics. A per-thread journal spans interrupts and parallel branches."""

import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from hashlib import sha256
from inspect import signature
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Any
from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from langgraph.config import get_stream_writer
from langgraph.errors import GraphInterrupt

from scout.narrate import narrate

_active: ContextVar[Callable[..., None] | None] = ContextVar("trace", default=None)
_lock = Lock()


def emit(kind: str, message: str, **data: Any) -> None:
    """Only allow explicit summaries here. Never serialize config, messages or exceptions."""
    if writer := _active.get():
        writer(kind, message, **data)


@contextmanager
def timed(kind: str, message: str, **data: Any) -> Iterator[None]:
    start = perf_counter()
    success = False
    try:
        yield
        success = True
    finally:
        emit(
            kind, message, ok=success, latency_ms=round((perf_counter() - start) * 1000, 2), **data
        )


def _journal(thread: str) -> Path:
    return Path(".cache/traces") / (sha256(thread.encode()).hexdigest() + ".jsonl")


def _save(journal: Path, folder: Path) -> None:
    """Publish the complete trace atomically, including the terminal node's finish."""
    folder.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in journal.read_text().splitlines()]
    temp = folder / "trace.json.tmp"
    temp.write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    temp.replace(folder / "trace.json")
    journal.unlink()


@dataclass
class _Journal:
    """A node invocation has its own id even when many Send branches run concurrently."""

    name: str
    path: Path
    stream: Callable[[Any], None]
    invocation: str = field(default_factory=lambda: uuid4().hex)
    errors: list[str] = field(default_factory=list)

    def record(self, kind: str, message: str, **data: Any) -> None:
        row = dict(
            node=self.name,
            event=kind,
            message=message,
            invocation=self.invocation,
            at=datetime.now(UTC).isoformat(),
            **data,
        )
        if say := narrate(row):
            row["say"] = say
        self.stream(row)
        try:
            with _lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a") as out:
                    out.write(json.dumps(row) + "\n")
        except OSError as exc:
            self.errors.append(f"Trace unavailable: {exc}")

    def finish(self, result: dict[str, Any], root: Path) -> None:
        if self.name in ("render", "stop") and not self.errors:
            folder = Path(result.get("output_dir") or root / self.path.stem)
            try:
                _save(self.path, folder)
                result["trace_path"] = str(folder / "trace.json")
            except (ValueError, OSError) as exc:
                self.errors.append(f"Cannot save trace: {exc}")
        if self.errors:
            result.setdefault("tech_notes", []).extend(dict.fromkeys(self.errors))


def traced(fn: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
    """Wrap a node without changing its state contract or routing."""
    name = fn.__name__
    needs_config = "config" in signature(fn).parameters

    def invoke(state: Any, config: RunnableConfig) -> dict[str, Any]:
        settings = config.get("configurable", {})
        thread = str(settings.get("thread_id") or uuid4().hex)
        journal = _Journal(name, _journal(thread), get_stream_writer())
        token = _active.set(journal.record)
        status = "failed"
        start = perf_counter()
        try:
            emit("start", f"{name} started")
            result = fn(state, config) if needs_config else fn(state)
            status = "done"
        except GraphInterrupt:
            status = "paused"
            raise
        finally:
            ms = round((perf_counter() - start) * 1000, 2)
            emit("finish", f"{name} {status} ({ms:g} ms)", status=status, latency_ms=ms)
            _active.reset(token)
        journal.finish(result, Path(settings.get("runs_dir", "runs")))
        return result

    return invoke
