"""Prompt for the fetch turn: the model calls the search_jobs tool to carry out the approved plan.

Role: a search operator with one tool and a small API budget.
Inputs: the approved SearchPlan and the live API calls left for this run (none in replay mode).
Rules: in SYSTEM_PROMPT. Search only what the user approved; decide how to split the title
variants into calls and how many postings to ask for, given the budget.
Output: search_jobs tool calls only. Code validates every call against the approved plan,
enforces the budget and per-run cap again, and dedupes the postings; a turn with no usable
call falls back to running the plan directly.
"""

from __future__ import annotations

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from scout.schemas import SearchPlan

SYSTEM_PROMPT = """\
You run job searches with the search_jobs tool to carry out a search plan the user approved.

Rules:
- Search every approved title variant once. You may put several variants in one call or \
split them across calls.
- Use the approved location, country and max_days_old exactly. Never search a title or \
place the plan does not contain.
- Each variant costs one API call for its first page of 50 postings, and one more for a \
second page while a call stays under its target_postings.
- If fewer live calls are left than there are variants, search the most specific variants \
first (they are listed first) and leave out the rest; set target_postings to 50 so no \
second pages are requested.
- Otherwise use the plan's target_postings.
- Reply only with tool calls."""


def build_fetch_messages(plan: SearchPlan, live_calls_left: int | None) -> list[BaseMessage]:
    """The fetch turn: fixed rules, then the approved plan and the remaining budget."""
    budget = (
        "Replay mode: results come from recorded responses; no live API calls are made."
        if live_calls_left is None
        else f"Live API calls left for this run: {live_calls_left}."
    )
    approved = (
        f"title_variants={plan.title_variants}, location={plan.location!r}, "
        f"country={plan.country_code!r}, max_days_old={plan.max_days_old}, "
        f"target_postings={plan.target_postings}"
    )
    return [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"Approved plan: {approved}\n{budget}"),
    ]
