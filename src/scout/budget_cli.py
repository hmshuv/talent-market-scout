"""``scout-budget``: show how many Adzuna live calls are used and how many remain.

Why: the free key allows only 25 calls in total, so the remaining budget must be visible
before anyone starts a live run. Reads only Adzuna settings: no LLM keys needed.
This is a command-line entry point, so it prints.
"""

from __future__ import annotations

import sys

from scout.config import ConfigError, get_adzuna_settings
from scout.tools.adzuna import CACHE_PATH, FIXTURES_DIR
from scout.tools.adzuna_store import ResponseCache


def main() -> int:
    """Print budget, limits and the last live call. Exit code 2 means a config problem."""
    try:
        settings = get_adzuna_settings()
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 2
    cache = ResponseCache(CACHE_PATH)
    status = cache.budget_status(settings.adzuna_call_budget)
    fixtures = len(list(FIXTURES_DIR.glob("*.json"))) if FIXTURES_DIR.is_dir() else 0
    print(f"Adzuna calls used: {status.used} of {status.budget} ({status.remaining} remaining)")
    print(
        f"Mode: {settings.adzuna_mode} | per-run cap: {settings.adzuna_max_calls_per_run} | "
        f"cache TTL: {settings.adzuna_cache_ttl_hours:g}h"
    )
    print(f"Ledger: {CACHE_PATH} | replay fixtures: {fixtures} in {FIXTURES_DIR}")
    last = cache.last_call()
    if last is not None:
        query = last.query
        print(
            f"Last live call: {last.called_at:%Y-%m-%d %H:%M} UTC, '{query.get('what')}' in "
            f"{query.get('where')} ({query.get('country')}) page {query.get('page')}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
