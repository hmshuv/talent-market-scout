"""Prompt for the plan call: turn a clear HiringRequest into a SearchPlan.

Role: a recruiting researcher choosing job-board search phrases for one role in one city.
Inputs: the parsed request (role, location, country, optional seniority and work mode).
Rules: in SYSTEM_PROMPT. Variants are titles employers really post under for the SAME job,
never broader or adjacent roles, because every variant spends API quota and a wrong variant
mixes another market into the numbers.
Output: SearchPlan. Code then pins location and country to the request and puts the user's
own role first (scout.nodes.plan), so the LLM chooses only the extra variants and recency.
"""

from __future__ import annotations

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from scout.schemas import MAX_TITLE_VARIANTS, HiringRequest

SYSTEM_PROMPT = f"""\
You plan a job-board search that will measure the market for one role in one location.

title_variants: 1 to {MAX_TITLE_VARIANTS} search phrases, most specific first.
- The first is the role itself, in lower case.
- Add a variant only if employers commonly post the SAME job under that title \
(e.g. "data analyst" -> "business intelligence analyst"). Never add a broader or different \
role (not "analyst", not "data scientist"): it would mix another market into the numbers.
- Do not add seniority or work-mode words; those are filtered later, and adding them shrinks \
the sample.
- Fewer is better than wrong: one variant is fine for a precise title.

max_days_old: 30 by default; 60 for rare or senior roles where 30 days yields few postings.
target_postings: 100.
location and country_code: copy them from the request.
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
        f'country_code="{request.country_code}", seniority="{request.seniority}", '
        f'work_mode="{request.work_mode}"'
    )
    return [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=f"Request: {fields}")]
