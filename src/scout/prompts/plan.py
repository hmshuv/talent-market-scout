"""Prompt for the plan call: turn a clear HiringRequest into a SearchPlan.

Role: a recruiting researcher choosing job-board search phrases for one role in one place.
Inputs: the parsed request (role, place and its scope, country, seniority, work mode).
Rules: in SYSTEM_PROMPT. Variants are titles employers really post under for the SAME job,
never broader or adjacent roles, because every variant spends API quota and a wrong variant
mixes another market into the numbers.
Output: SearchPlan. Code then pins the place, scope, remote filter and country to the request
and puts the user's own role first (scout.nodes.plan), so the LLM chooses only the extra
variants and recency. For an intern search the variants name the internship, because intern
postings are a separate market (stipends, not salaries).
"""

from __future__ import annotations

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from scout.knowledge import variants
from scout.schemas import MAX_TITLE_VARIANTS, HiringRequest

SYSTEM_PROMPT = f"""\
You plan a job-board search that will measure the market for one role in one place (a city, \
a state or region, or a whole country).

title_variants: 1 to {MAX_TITLE_VARIANTS} search phrases, most specific first.
- The first is the role itself, in lower case.
- Add a variant only if employers commonly post the SAME job under that title \
(e.g. "data analyst" -> "business intelligence analyst"). Never add a broader or different \
role (not "analyst", not "data scientist"): it would mix another market into the numbers.
- Do not add seniority or work-mode words (no "senior", no "remote"): seniority is filtered \
later, remote is a search filter, and the extra words shrink the sample.
- Exception: when seniority is "intern", end every variant with "intern" ("ai engineer \
intern", "machine learning intern"): internships are a separate market.
- Never add preferences (e.g. PPO) or pay to a variant.
- Fewer is better than wrong: one variant is fine for a precise title.

max_days_old: 30 by default; 60 for rare or senior roles where 30 days yields few postings.
target_postings: 100.
location, location_scope, remote and country_code: copy them from the request.
rationale: one sentence on why these variants.

Example
Request: role="Backend Engineer", location="Pune", country_code="in", seniority="senior"
Plan: title_variants=["backend engineer", "backend developer"], location="Pune", \
country_code="in", max_days_old=60, target_postings=100, rationale="Employers post this \
role as engineer or developer; senior roles are rarer, so 60 days keeps the sample usable.\""""


def build_plan_messages(request: HiringRequest) -> list[BaseMessage]:
    """The plan conversation: fixed rules, then the parsed request."""
    fields = (
        f'role="{request.role}", location="{request.location}", '
        f'location_scope="{request.location_scope}", country_code="{request.country_code}", '
        f'seniority="{request.seniority}", work_mode="{request.work_mode}"'
    )
    return [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(
            content=f"Request: {fields}\nRelated titles to consider: {variants(request.role or '')}"
        ),
    ]
