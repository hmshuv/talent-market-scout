"""Each job source's live-call budget, as one record the CLI and the UI both show.

Why: the free quotas are tiny (Adzuna 25 calls in total, JSearch 150 requests a month), so
whoever starts a live run must see what is left first. Reads source settings and the call
ledgers only: no network, no LLM keys.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scout.config import SourceMode, get_adzuna_settings, get_jsearch_settings
from scout.sources import adzuna, jsearch
from scout.sources.guarded import Guard
from scout.sources.store import BudgetWindow, LiveCall, ResponseCache


@dataclass(frozen=True)
class SourceBudget:
    label: str
    mode: SourceMode
    used: int
    budget: int
    window: BudgetWindow
    per_run_cap: int
    ttl_hours: float
    ledger: Path
    fixtures: Path
    recorded: int
    last_call: LiveCall | None

    @property
    def remaining(self) -> int:
        return max(self.budget - self.used, 0)

    @property
    def period(self) -> str:
        """' this month' for a monthly budget, '' for a lifetime one."""
        return " this month" if self.window == "month" else ""


def _budget(guard: Guard, ledger: Path, fixtures: Path, window: BudgetWindow) -> SourceBudget:
    cache = ResponseCache(ledger, label=guard.label, window=window)
    status = cache.budget_status(guard.budget)
    return SourceBudget(
        label=guard.label,
        mode=guard.mode,
        used=status.used,
        budget=status.budget,
        window=window,
        per_run_cap=guard.per_run_cap,
        ttl_hours=guard.ttl_hours,
        ledger=ledger,
        fixtures=fixtures,
        recorded=len(list(fixtures.glob("*.json"))) if fixtures.is_dir() else 0,
        last_call=cache.last_call(),
    )


def source_budgets() -> list[SourceBudget]:
    """Both sources, enabled or not (a budget is spent per key). Raises ConfigError."""
    return [
        _budget(adzuna.guard_for(get_adzuna_settings()), adzuna.CACHE_PATH,
                adzuna.FIXTURES_DIR, "lifetime"),
        _budget(jsearch.guard_for(get_jsearch_settings()), jsearch.CACHE_PATH,
                jsearch.FIXTURES_DIR, "month"),
    ]  # fmt: skip


def describe_query(query: dict[str, Any]) -> str:
    """Adzuna records 'what' and 'where'; JSearch one 'query' text ('data analyst in pune')."""
    text = query.get("what") or query.get("query")
    where = f" in {query['where']}" if "where" in query else ""
    return f"'{text}'{where} ({query.get('country')}) page {query.get('page')}"
