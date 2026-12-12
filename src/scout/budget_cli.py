"""``scout-budget``: show each job source's live calls used and remaining.

Why: Adzuna's free key allows 25 calls in total and JSearch's plan 150 requests a month, so
the remaining budgets must be visible before anyone starts a live run. Reads only source
settings: no LLM keys needed. This is a command-line entry point, so it prints.
"""

from __future__ import annotations

import sys

from scout.config import ConfigError
from scout.sources.budget import SourceBudget, describe_query, source_budgets


def _print(budget: SourceBudget) -> None:
    print(
        f"{budget.label} calls used{budget.period}: {budget.used} of {budget.budget} "
        f"({budget.remaining} remaining)"
    )
    print(
        f"  Mode: {budget.mode} | per-run cap: {budget.per_run_cap} | "
        f"cache TTL: {budget.ttl_hours:g}h"
    )
    print(f"  Ledger: {budget.ledger} | recorded fixtures: {budget.recorded} in {budget.fixtures}")
    if budget.last_call is not None:
        when, query = budget.last_call.called_at, describe_query(budget.last_call.query)
        print(f"  Last live call: {when:%Y-%m-%d %H:%M} UTC, {query}")


def main() -> int:
    """Print each source's budget, limits and last live call. Exit 2 on a config problem."""
    try:
        budgets = source_budgets()
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 2
    for budget in budgets:
        _print(budget)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
