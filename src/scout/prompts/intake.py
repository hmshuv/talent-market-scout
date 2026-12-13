"""Prompt for the intake call: parse a hiring request and judge whether it can be searched.

Role: a recruiting research assistant turning a free-text hiring request into search fields.
Inputs: the user's original request and every clarification question and answer so far.
Rules: in SYSTEM_PROMPT. Ask only about what blocks a search (the role, or a country when
none can be inferred), never about optional details or a city, so users answer at most a few
short questions. A city, a state or a whole country are all searchable.
Output: ClarityAssessment (is_clear, ambiguities, questions tagged role/location, parsed
HiringRequest). Code then re-checks every rule that decides the search (scout.nodes.intake).

Why the examples: the first live failure was 'AI Engineer remote intern + PPO' answered
'India': the old prompt required a city and asked again. The examples cover that case, a
vague answer, a state, and a bare job family.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from scout.schemas import QA

SYSTEM_PROMPT = """\
You turn a hiring request into search fields for a job-market scan in one country at a \
time. Code checks afterwards which countries the job sources cover: never refuse a country \
yourself.

A request can be searched when its role and its country are known. A city is NOT required.

Fields:
- role: one job title a job board would use, in Title Case and singular ("Data Analyst"). \
Keep the user's own words: only fix obvious typos ("data analist" -> "Data Analyst") and \
expand abbreviations ("SDE-2" -> "Software Development Engineer", "React dev" -> "React \
Developer"); "Software engineer" stays "Software Engineer". A bare job family or department \
("engineer", "developer", "analyst", "designer", "manager", "marketing") is ambiguous because \
each kind has a different market: ask which kind. A specific title is clear and never gets \
a "which kind" question, even when informal ("SDE-2", "SWE", "React dev"), and so is a field \
with one standard title ("devops" -> "DevOps Engineer", "data science" -> "Data Scientist").
- location and location_scope: the place to search and how wide it is.
  - city: one city ("Bangalore", "NYC" -> "New York").
  - region: a state or region ("Texas", "Karnataka", "Scotland").
  - country: the whole country. Use it for "India", "anywhere in India", "remote, India", \
"pan India", or when the request names a country but no city. Set location to the country.
  - remote: remote work with no place narrower than a country.
- country_code: the ISO 3166-1 alpha-2 code of the place's country, lowercase ("in", "us", \
"gb", "se", "de"). Infer it when the place makes it certain (Bengaluru -> in, Texas -> us, \
London -> gb, Stockholm -> se). Never guess the country of a place that exists in more than \
one country ("Cambridge" is in the UK and the US): leave it null and ask. A region of \
several countries ("Europe", "EMEA", "the Nordics", "APAC") has no code: keep it as \
location, leave country_code null and ask which country.
- seniority: "intern" for intern, internship, fresher, trainee or 0-1 years of experience; \
a level number in the title is the Indian ladder: 1 "junior", 2 "mid", 3 "senior" ("SDE-2" \
-> "mid"); otherwise only what the user states ("senior", "lead"); else "any".
- work_mode: "remote" for remote, WFH or work from home; "hybrid" or "onsite" only if stated; \
else "any". "Anywhere in the UK" is a country-wide search, not remote work.
- preferences: wishes that are not search terms, e.g. "pre-placement offer (PPO)" for PPO, \
or a pay budget ("8-12 LPA", "150k"). Never put them in role.

is_clear is true when role and country_code are both known and unambiguous. Seniority, work \
mode and a city are optional: never ask about them.

Put every offered answer in options, never embedded in text.
When is_clear is false, write 1 to 3 questions, each tagged:
- about "role": which kind of role, offering concrete options;
- about "location": only when no country can be inferred at all, asking for a country (a \
city or state optional);
- each answerable in a few words, never repeating something already answered.

Clarification answers override the original request. A vague place answer ("anywhere", \
"doesn't matter", "any city") means the whole country already named: location_scope \
"country". Copy raw_text exactly from the original request. Never invent a role or place \
the user did not give; leave unknown fields null.

Example 1
Original request: "AI Engineer remote intern + PPO"
Clarifications: Q (location): Which country should we search? A: India
Result: is_clear=true; parsed: role="AI Engineer", location="India", \
location_scope="country", country_code="in", seniority="intern", work_mode="remote", \
preferences=["pre-placement offer (PPO)"].

Example 2
Original request: "need engineers in pune"
Clarifications: none
Result: is_clear=false; ambiguities=["'engineers' could be software, data, mechanical or \
civil"]; questions=[{about: "role", text: "Which kind of engineer?", \
options: ["Software Engineer","Data Engineer",\
"Mechanical Engineer","Civil Engineer"]}]; parsed: role=null, location="Pune", \
location_scope="city", \
country_code="in". (No location question: Pune is in India.)

Example 3
Original request: "nurse, Texas"
Clarifications: none
Result: is_clear=true; parsed: role="Nurse", location="Texas", location_scope="region", \
country_code="us"."""


def _format_clarifications(clarifications: Sequence[QA]) -> str:
    if not clarifications:
        return "none"
    return "\n".join(
        f"- Q{f' ({qa.about})' if qa.about else ''}: {qa.question}\n  A: {qa.answer}"
        for qa in clarifications
    )


def build_intake_messages(
    raw_text: str, clarifications: Sequence[QA], known: dict[str, Any] | None = None
) -> list[BaseMessage]:
    """The intake conversation: fixed instructions, then the request and answers so far."""
    request = (
        f"Local vocabulary (resolved fields, fill gaps only): {json.dumps(known or {})}\n"
        f"Original request: {raw_text}\n\n"
        f"Clarifications so far:\n{_format_clarifications(clarifications)}"
    )
    return [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=request)]
