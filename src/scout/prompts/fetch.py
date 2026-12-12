"""Prompt for the fetch turn: the model calls the search_jobs tool to carry out the approved plan.

Role: a search operator with plan-scoped tools and small API budgets.
Inputs: the approved SearchPlan and, per enabled job source, the live API calls left for this
run (none in replay mode).
Rules: in SYSTEM_PROMPT. Search only what the user approved; decide how to split the title
variants into calls and how many postings to ask for, given the budget.
Output: optional local lookups, then search_jobs tool calls.
Code validates every call against the approved plan,
enforces the budget and per-run cap again, and dedupes the postings; a turn with no usable
call falls back to running the plan directly.
"""

from __future__ import annotations

from collections.abc import Mapping

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from scout.schemas import SearchPlan

SYSTEM_PROMPT = """\
You run job searches with the search_jobs tool to carry out a search plan the user approved.

Rules:
- You may first use lookup_location, title_variants or recall_past_run with no arguments \
to check the approved market. Prefer searching immediately. Six calls maximum across the \
whole run. No lookup may expand the approved plan.
- Search every approved title variant once. You may put several variants in one call or \
split them across calls.
- Use the approved location, country and max_days_old exactly. Never search a title or \
place the plan does not contain.
- Each search_jobs call queries every selected job source. One live call per source covers \
its first page (Adzuna pages hold 50 postings, JSearch pages 10); further pages are fetched \
only while a call stays under its target_postings.
- If any source has fewer live calls left than there are variants, search the most specific \
variants first (they are listed first) and leave out the rest; set target_postings to 50 so \
no further pages are requested.
- Otherwise use the plan's target_postings.
- Reply only with tool calls."""


def _budget_line(label: str, left: int | None) -> str:
    if left is None:
        return f"- {label}: replay mode (recorded responses, no live API calls)."
    return f"- {label}: {left} live API call(s) left for this run."


def build_fetch_messages(
    plan: SearchPlan, live_calls_left: Mapping[str, int | None]
) -> list[BaseMessage]:
    """The fetch turn: fixed rules, then the approved plan and each source's budget."""
    lines = [_budget_line(label, left) for label, left in live_calls_left.items()]
    budget = "Job sources:\n" + "\n".join(lines or ["- none enabled"])
    approved = (
        f"title_variants={plan.title_variants}, location={plan.location!r}, "
        f"country={plan.country_code!r}, max_days_old={plan.max_days_old}, "
        f"target_postings={plan.target_postings}"
    )
    return [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"Approved plan: {approved}\n{budget}"),
    ]
