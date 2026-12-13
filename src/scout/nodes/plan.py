"""plan node: turn the HiringRequest into a SearchPlan (title variants, location, recency).

Why: an explicit plan can be shown, approved and edited before any quota is spent. The LLM
suggests extra title variants; code pins what must not drift (the place, its scope, the
remote filter, the country, the user's own role as the first variant), and a deterministic
plan stands in if the LLM fails.
"""

from __future__ import annotations

import logging
from typing import Any

from scout.analysis.hiring_terms import names_intern_level, without_conversion_terms
from scout.llm import StructuredCallError, structured_call
from scout.progress import report
from scout.prompts.plan import build_plan_messages
from scout.schemas import HiringRequest, SearchPlan, SearchScope
from scout.sources.countries import source_note
from scout.state import ScoutState

logger = logging.getLogger(__name__)

DEFAULT_MAX_DAYS_OLD = 30
"""A month of postings reflects the current market; older ones may already be filled."""
DEFAULT_TARGET_POSTINGS = 100
"""Two pages of 50: enough for High confidence (>= 30) after relevance filtering, within the
per-run API call cap."""


SEARCH_SCOPES: dict[str, SearchScope] = {"city": "city", "region": "region", "country": "country"}
"""Request scope -> plan scope; intake has already turned 'remote' into country + remote."""


def searched_role(request: HiringRequest) -> str:
    """The user's role as the first search phrase. An intern search says 'intern': an
    internship is its own market (stipends, not salaries), and Adzuna matches every word."""
    role = " ".join((request.role or "").lower().split())
    if request.seniority == "intern" and not names_intern_level(role):
        return f"{role} intern"
    return role


def _where(request: HiringRequest) -> dict[str, object]:
    """The place fields of a plan, exactly as intake settled them."""
    return {
        "location": request.location or "",
        "location_scope": SEARCH_SCOPES.get(request.location_scope or "city", "city"),
        "remote": request.work_mode == "remote",
        "country_code": request.country_code or "in",
    }


def pin_to_request(plan: SearchPlan, request: HiringRequest) -> SearchPlan:
    """The user's role is always searched first, in the place they asked for.

    The LLM may reword or drop the role, 'correct' the city or widen it; none is its call.
    """
    return SearchPlan.model_validate(
        {
            **plan.model_dump(),
            "title_variants": [
                searched_role(request),
                *[without_conversion_terms(title) for title in plan.title_variants],
            ],
            **_where(request),
        }
    )


def fallback_plan(request: HiringRequest) -> SearchPlan:
    """The simplest sound plan: the requested title only, default recency and target."""
    return SearchPlan.model_validate(
        {
            "title_variants": [searched_role(request)],
            **_where(request),
            "max_days_old": DEFAULT_MAX_DAYS_OLD,
            "target_postings": DEFAULT_TARGET_POSTINGS,
            "rationale": "Searched the requested title only: the planning model was unavailable.",
        }
    )


def describe_plan(plan: SearchPlan) -> str:
    variants = ", ".join(f"'{variant}'" for variant in plan.title_variants)
    return f"{variants} in {plan.place}, posted in the last {plan.max_days_old} days"


def plan(state: ScoutState) -> dict[str, Any]:
    """Propose a search plan for the approval step."""
    request = state["request"]
    report("plan", "Planning the search")
    update: dict[str, Any] = {}
    try:
        proposed, model = structured_call(SearchPlan, build_plan_messages(request), purpose="fast")
        search_plan = pin_to_request(proposed, request)
        update["models_used"] = [model]
    except StructuredCallError as exc:
        logger.warning("Planning failed: %s", exc)
        search_plan = fallback_plan(request)
        update["warnings"] = ["Only the requested title was searched (no related titles)."]
        update["tech_notes"] = [f"Planning model failed: {exc}"]
    report("plan", f"Proposed: {describe_plan(search_plan)}")
    if note := source_note(search_plan.country_code):
        update["assumptions"] = [note]  # the client should know a source was left out
    return {**update, "plan": search_plan}
