"""plan node: turn the HiringRequest into a SearchPlan (title variants, location, recency).

Why: an explicit plan can be shown, approved and edited before any quota is spent. The LLM
suggests extra title variants; code pins what must not drift (location, country, the user's
own role as the first variant), and a deterministic plan stands in if the LLM fails.
"""

from __future__ import annotations

import logging
from typing import Any

from scout.llm import StructuredCallError, structured_call
from scout.progress import report
from scout.prompts.plan import build_plan_messages
from scout.schemas import HiringRequest, SearchPlan
from scout.state import ScoutState

logger = logging.getLogger(__name__)

DEFAULT_MAX_DAYS_OLD = 30
"""A month of postings reflects the current market; older ones may already be filled."""
DEFAULT_TARGET_POSTINGS = 100
"""Two pages of 50: enough for High confidence (>= 30) after relevance filtering, within the
per-run API call cap."""


def pin_to_request(plan: SearchPlan, request: HiringRequest) -> SearchPlan:
    """The user's role is always searched first, in the place they asked for.

    The LLM may reword or drop the role, or 'correct' the city; neither is its call.
    """
    role = " ".join((request.role or "").lower().split())
    return SearchPlan.model_validate(
        {
            **plan.model_dump(),
            "title_variants": [role, *plan.title_variants],
            "location": request.location,
            "country_code": request.country_code,
        }
    )


def fallback_plan(request: HiringRequest) -> SearchPlan:
    """The simplest sound plan: the requested title only, default recency and target."""
    return SearchPlan(
        title_variants=[(request.role or "").lower()],
        location=request.location or "",
        country_code=request.country_code or "in",
        max_days_old=DEFAULT_MAX_DAYS_OLD,
        target_postings=DEFAULT_TARGET_POSTINGS,
        rationale="Searched the requested title only: the planning model was unavailable.",
    )


def describe_plan(plan: SearchPlan) -> str:
    variants = ", ".join(f"'{variant}'" for variant in plan.title_variants)
    return f"{variants} in {plan.location}, posted in the last {plan.max_days_old} days"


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
    return {**update, "plan": search_plan}
