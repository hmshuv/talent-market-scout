"""Prompt for the intake call: parse a hiring request and judge whether it can be searched.

Role: a recruiting research assistant turning a free-text hiring request into search fields.
Inputs: the user's original request and every clarification question and answer so far.
Rules: in SYSTEM_PROMPT. Ask only about what blocks a search (role, location), never about
optional details, so users answer at most a few short questions.
Output: ClarityAssessment (is_clear, ambiguities, questions, parsed HiringRequest).
"""

from __future__ import annotations

from collections.abc import Sequence

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from scout.schemas import QA

SYSTEM_PROMPT = """\
You turn a hiring request into search fields for a job-market scan. The scan uses a job board \
that covers only India (country code "in"), the United States ("us") and the United Kingdom \
("gb").

Decide whether the request can be searched as it stands:
- role: one job title a job board would use, e.g. "Data Analyst" or "Backend Engineer". A bare \
job family ("engineer", "developer", "analyst", "designer", "manager") is ambiguous because \
each kind has a different market: ask which kind.
- location: a city or region in India, the US or the UK. A place outside those countries \
cannot be searched: ask for one inside them. Never guess the country of a city name that \
exists in more than one of them (e.g. "Cambridge"): ask.
- country_code: "in", "us" or "gb", taken from the location.

is_clear is true only when role, location and country_code are all unambiguous. Seniority and \
work mode are optional: fill them only when the user states them ("senior", "remote"), and \
never ask about them.

When is_clear is false, write 1 to 3 questions:
- only about the role or the location;
- each answerable in a few words, offering concrete options;
- never repeating something the clarifications already answer.

Parsing rules:
- Clarification answers override the original request.
- Write role in Title Case and singular ("Data Analyst", not "data analysts").
- Copy raw_text exactly from the original request.
- Never invent a role or location the user did not give; leave unknown fields null.

Example
Original request: "need engineers in pune"
Clarifications: none
Result: is_clear=false; ambiguities=["'engineers' could be software, data, mechanical or \
civil"]; questions=["Which kind of engineer: software, data, mechanical or civil?"]; parsed: \
role=null, location="Pune", country_code="in"."""


def _format_clarifications(clarifications: Sequence[QA]) -> str:
    if not clarifications:
        return "none"
    return "\n".join(f"- Q: {qa.question}\n  A: {qa.answer}" for qa in clarifications)


def build_intake_messages(raw_text: str, clarifications: Sequence[QA]) -> list[BaseMessage]:
    """The intake conversation: fixed instructions, then the request and answers so far."""
    request = (
        f"Original request: {raw_text}\n\n"
        f"Clarifications so far:\n{_format_clarifications(clarifications)}"
    )
    return [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=request)]
