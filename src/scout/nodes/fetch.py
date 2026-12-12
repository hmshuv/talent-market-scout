"""fetch node: run the SearchPlan against Adzuna and merge deduped postings into state.

Why: the single point where external data enters the graph, so failures become warnings here.
The Adzuna client already turns HTTP errors, budget limits and missing replay fixtures into
warnings; this node also catches setup failures (bad config, unreadable cache) so a broken
environment ends in run notes, not a stack trace.
"""

from __future__ import annotations

import logging
import sqlite3
from typing import Any

from langchain_core.runnables import RunnableConfig

from scout.config import ConfigError
from scout.nodes.broaden import ENOUGH_POSTINGS, MAX_BROADENS, should_broaden
from scout.nodes.plan import describe_plan
from scout.progress import report
from scout.state import ScoutState
from scout.tools.adzuna import PROCESS_RUN_ID, AdzunaError, SearchResult, search_jobs

logger = logging.getLogger(__name__)


def _run_id(config: RunnableConfig) -> str:
    """The thread id: the per-run API call cap counts calls per conversation."""
    return str(config.get("configurable", {}).get("thread_id") or PROCESS_RUN_ID)


def _search(state: ScoutState, config: RunnableConfig) -> SearchResult:
    plan = state["plan"]
    args = {
        "title_variants": plan.title_variants,
        "location": plan.location,
        "country": plan.country_code,
        "max_days_old": plan.max_days_old,
        "target_postings": plan.target_postings,
        "run_id": _run_id(config),
    }
    result: SearchResult = search_jobs.invoke(args)
    return result


def _thin_sample_warning(total: int, state: ScoutState) -> list[str]:
    """Warn once, when the sample is final: no broadening step will follow this fetch."""
    attempts = state.get("broaden_attempts", 0)
    if total >= ENOUGH_POSTINGS or should_broaden(total, attempts, state["plan"]):
        return []
    return [
        f"Only {total} postings after {attempts} of {MAX_BROADENS} broadening step(s) "
        f"(target {ENOUGH_POSTINGS}); figures from this sample carry lower confidence."
    ]


def fetch(state: ScoutState, config: RunnableConfig) -> dict[str, Any]:
    """Search Adzuna for the current plan and add the postings not seen before."""
    report("fetch", f"Searching Adzuna: {describe_plan(state['plan'])}")
    known = state.get("postings", {})
    try:
        result = _search(state, config)
    except (ConfigError, AdzunaError, sqlite3.Error, OSError) as exc:
        logger.warning("Search failed: %s", exc)
        result = SearchResult(postings=[], warnings=[f"Job search failed: {exc}"])
    new = {posting.id: posting for posting in result.postings if posting.id not in known}
    total = len(known) + len(new)
    report("fetch", f"Found {len(result.postings)} postings, {len(new)} new ({total} in total)")
    return {
        "postings": new,
        "raw_fetched_count": state.get("raw_fetched_count", 0) + result.raw_count,
        "queries_run": result.queries_run,
        "warnings": [*result.warnings, *_thin_sample_warning(total, state)],
    }
