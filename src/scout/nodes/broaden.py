"""broaden node: widen the SearchPlan when too few postings came back.

Why: thin samples give low-confidence numbers. Broadening is deterministic (no LLM) and
ordered so the user's question changes as little as possible: first older postings in the
same place, then the whole country (skipped when the search is already country-wide).
Capped at MAX_BROADENS to bound API use, and every step is written to the run notes because
it changes what the numbers describe.

Postings are counted after dedupe and the title prefilter (analysis/relevance.py), before
the LLM's finer relevance check, which runs later in analyse_batch.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

from scout.knowledge import normal, variants
from scout.progress import report
from scout.schemas import COUNTRY_SEARCH_NAMES, SearchPlan
from scout.state import ScoutState

ENOUGH_POSTINGS = 30
"""Below 30 postings a median moves a lot with each posting; 30 is also the High-confidence
floor in scoring, so broadening aims for the same bar."""
MAX_BROADENS = 2
"""Each broaden costs up to one API call per title variant; two steps cover both strategies."""

OLDER_POSTINGS_DAYS = 90
"""A quarter of postings: still recent pay data, three times the default sample window.
Recency is widened once, to this; going further mixes in pay from a different market."""


class Broadening(NamedTuple):
    plan: SearchPlan
    note: str


def _older_postings(plan: SearchPlan) -> Broadening | None:
    if plan.max_days_old >= OLDER_POSTINGS_DAYS:
        return None
    days = OLDER_POSTINGS_DAYS
    note = f"widened to postings from the last {days} days (was {plan.max_days_old})"
    return Broadening(plan.model_copy(update={"max_days_old": days}), note)


def _whole_country(plan: SearchPlan) -> Broadening | None:
    """Skipped for a search that is already country-wide: there is nothing wider."""
    if plan.location_scope == "country":
        return None
    country = COUNTRY_SEARCH_NAMES[plan.country_code]
    note = (
        f"widened the search from {plan.location} to all of {country}, so demand and pay "
        f"figures describe {country}, not {plan.location} alone"
    )
    wider = plan.model_copy(update={"location": country, "location_scope": "country"})
    return Broadening(wider, note)


STRATEGIES: tuple[Callable[[SearchPlan], Broadening | None], ...] = (
    _older_postings,
    _whole_country,
)


def next_broadening(plan: SearchPlan) -> Broadening | None:
    """The first strategy that still changes the plan, or None when nothing is left."""
    for strategy in STRATEGIES:
        step = strategy(plan)
        if step is not None:
            return step
    return None


def should_broaden(posting_count: int, attempts: int, plan: SearchPlan) -> bool:
    """Shared by route_after_fetch and fetch's thin-sample warning, so they never disagree."""
    return (
        posting_count < ENOUGH_POSTINGS
        and attempts < MAX_BROADENS
        and next_broadening(plan) is not None
    )


def broaden(state: ScoutState) -> dict[str, Any]:
    """Apply the next broadening strategy and record why."""
    plan = state["plan"]
    attempts = state.get("broaden_attempts", 0) + 1
    count = state.get("relevant_count", 0)
    step = next_broadening(plan)
    if step is None:  # route_after_fetch only routes here when a step exists
        return {"broaden_attempts": attempts}
    # Prioritise family matches on wider searches, without adding unapproved titles.
    family = {normal(v) for v in variants(plan.title_variants[0])}
    first, *rest = step.plan.title_variants
    ordered = [first, *sorted(rest, key=lambda v: normal(v) not in family)]
    step = step._replace(plan=step.plan.model_copy(update={"title_variants": ordered}))
    message = f"Only {count} relevant postings (target {ENOUGH_POSTINGS}): {step.note}."
    report("broaden", f"Broadening {attempts}/{MAX_BROADENS}: {step.note}")
    return {"plan": step.plan, "broaden_attempts": attempts, "warnings": [message]}
