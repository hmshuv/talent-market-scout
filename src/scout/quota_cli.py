"""``scout-quota``: each model in the chains and whether a call to it can be made now.

Why: a free-tier quota spent by an eval or a busy hour silently moves runs down the chain.
Before a live run or a live eval, this shows which models are ready, which are skipped
until a reset the quota ledger recorded, and which have no API key, without a model call.
This is a command-line entry point, so it prints.
"""

from __future__ import annotations

import sqlite3
import sys
from dataclasses import dataclass

from scout.config import ConfigError, ModelSpec, Purpose, Settings, get_settings
from scout.model_quota import Exhaustion, get_quota_ledger


@dataclass(frozen=True)
class ModelStatus:
    """One listed model: the purposes it serves and its state now."""

    label: str
    purposes: tuple[Purpose, ...]
    status: str


def describe(spec: ModelSpec, settings: Settings, exhausted: dict[str, Exhaustion]) -> str:
    """'ready', 'no API key (set OPENROUTER_API_KEY)' or the ledger's reset in plain words."""
    if not settings.has_key(spec.provider):
        return f"no API key (set {spec.provider.upper()}_API_KEY): skipped"
    if (exhaustion := exhausted.get(spec.label)) is not None:
        return f"skipped: {exhaustion.describe()}"
    return "ready"


def statuses(settings: Settings, exhausted: dict[str, Exhaustion]) -> list[ModelStatus]:
    """Every model either chain lists, in chain order, each once."""
    listed: dict[ModelSpec, list[Purpose]] = {}
    purposes: tuple[Purpose, ...] = ("fast", "quality")
    for purpose in purposes:
        listed_in = settings.fast_models if purpose == "fast" else settings.quality_models
        for spec in listed_in:
            listed.setdefault(spec, []).append(purpose)
    return [
        ModelStatus(spec.label, tuple(serves), describe(spec, settings, exhausted))
        for spec, serves in listed.items()
    ]


def main() -> int:
    """Print each model's status. Exit 2 on a config problem, 1 if the ledger can't be read."""
    try:
        settings = get_settings()
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 2
    ledger = get_quota_ledger()
    try:
        exhausted = ledger.active()
    except (sqlite3.Error, OSError) as exc:
        print(f"Quota ledger {ledger.path} unreadable: {exc}", file=sys.stderr)
        return 1
    for model in statuses(settings, exhausted):
        print(f"{model.label} ({', '.join(model.purposes)}): {model.status}")
    print(f"Ledger: {ledger.path}. Only a 429 that names its reset is recorded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
