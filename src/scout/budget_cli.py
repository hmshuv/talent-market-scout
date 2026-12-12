"""``scout-budget``: show each job source's live calls used and remaining.

Why: Adzuna's free key allows 25 calls in total and JSearch's plan 150 requests a month, so
the remaining budgets must be visible before anyone starts a live run. Reads only source
settings: no LLM keys needed. This is a command-line entry point, so it prints.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from scout.config import ConfigError, get_adzuna_settings, get_jsearch_settings
from scout.sources import adzuna, jsearch
from scout.sources.guarded import Guard
from scout.sources.store import BudgetWindow, ResponseCache


def _report(guard: Guard, cache_path: Path, fixtures: Path, window: BudgetWindow) -> None:
    cache = ResponseCache(cache_path, label=guard.label, window=window)
    status = cache.budget_status(guard.budget)
    period = " this month" if window == "month" else ""
    print(
        f"{guard.label} calls used{period}: {status.used} of {status.budget} "
        f"({status.remaining} remaining)"
    )
    print(
        f"  Mode: {guard.mode} | per-run cap: {guard.per_run_cap} | cache TTL: {guard.ttl_hours:g}h"
    )
    recorded = len(list(fixtures.glob("*.json"))) if fixtures.is_dir() else 0
    print(f"  Ledger: {cache_path} | recorded fixtures: {recorded} in {fixtures}")
    last = cache.last_call()
    if last is not None:
        print(f"  Last live call: {last.called_at:%Y-%m-%d %H:%M} UTC, {_describe(last.query)}")


def _describe(query: dict[str, Any]) -> str:
    """Adzuna records 'what' and 'where'; JSearch one 'query' text ('data analyst in pune')."""
    text = query.get("what") or query.get("query")
    where = f" in {query['where']}" if "where" in query else ""
    return f"'{text}'{where} ({query.get('country')}) page {query.get('page')}"


def main() -> int:
    """Print each source's budget, limits and last live call. Exit 2 on a config problem."""
    try:
        adzuna_guard = adzuna.guard_for(get_adzuna_settings())
        jsearch_guard = jsearch.guard_for(get_jsearch_settings())
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 2
    _report(adzuna_guard, adzuna.CACHE_PATH, adzuna.FIXTURES_DIR, "lifetime")
    _report(jsearch_guard, jsearch.CACHE_PATH, jsearch.FIXTURES_DIR, "month")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
