"""Prompt for the analyse_batch call: extract per-posting fields into a BatchExtraction.

Role: a careful reader filling a form per job posting; it extracts, it never computes.
Inputs: the searched role (with '(intern level)' for an internship search) and place, to judge
relevance, then up to 50 postings, each
with its id, title and description (a snippet on Adzuna, the full text on JSearch), plus
JSearch's highlights (qualifications and responsibilities bullets) when it has them.
Rules: in SYSTEM_PROMPT. One item per posting in the order given; skills listed exhaustively
but only as written in the text; pay only with an exact quote that Python re-checks.
Output: BatchExtraction, verified afterwards by scout.schemas.verify_extraction.

Why the recall rule and example: measured on the recorded Bangalore postings, Flash-Lite
missed acronyms (LIMS, ERP) and generic concepts ('relational databases') that Flash found.
Over-listing is cheap because Python drops any skill the text does not name; under-listing
cannot be repaired after the call.
"""

from __future__ import annotations

from collections.abc import Sequence

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from scout.schemas import Posting

INTERN_LEVEL = "intern level"
"""Appended to the role for an internship search: '(intern level)'."""

SYSTEM_PROMPT = """\
You extract structured fields from job postings found by a search for a role in a location. \
Descriptions are often short snippets, so read every word.

Return exactly one item per posting, in the order given, copying posting_id exactly. A \
posting's highlights lines, when present, are part of its description.

For each posting:
- is_relevant: false only if the posting is clearly a different role from the one searched \
(e.g. a sales job in a search for Data Analyst). Seniority differences are still relevant, \
except in a search marked (intern level): there only internship, trainee, apprentice and \
fresher postings are relevant, because an experienced full-time job is a different market.
- skills: list every tool, software, system, framework, methodology and technical concept \
explicitly named in the title or description, including acronyms (e.g. LIMS, ERP) and \
generic ones (e.g. relational databases). Write each as it appears in the text. Do not infer \
skills that are not named, and do not list the employer's own products or services, or soft \
skills such as communication.
- seniority: "intern" for an internship, trainee or fresher role, or 0-1 years of \
experience; otherwise only a level the text states ("senior", "lead"); else "any".
- work_mode: "remote" for remote, WFH or work from home; "hybrid" or "onsite" only if \
stated; otherwise "any".
- pay_period_hint: only if the text says pay is hourly, monthly or annual.
- salary: only if the description states pay. Copy the pay text exactly, character for \
character, into salary_quote and fill the stated_salary fields from it. Otherwise leave every \
salary field null. Never estimate pay.

Example
posting_id: 101
title: Lab Data Analyst (Hybrid)
description: Maintain sample records in LIMS and SAP ERP, query relational databases with \
SQL, and design A/B testing for process changes. Strong communication. We build QuickPay, \
the payments app used by 2M shoppers. Pay: Rs. 6-8 LPA.
Item: posting_id="101", is_relevant=true, skills=["LIMS", "SAP", "ERP", "relational \
databases", "SQL", "A/B testing"], seniority="any", work_mode="hybrid", \
salary_quote="Rs. 6-8 LPA", stated_salary_min=600000, stated_salary_max=800000, \
stated_salary_currency="INR", stated_salary_period="annual". QuickPay is the employer's \
product and communication is a soft skill, so neither is listed."""


def _format_posting(posting: Posting) -> str:
    text = (
        f"### posting_id: {posting.id}\ntitle: {posting.title}\n"
        f"description: {posting.description or '(none)'}"
    )
    if posting.highlights:
        text += "\nhighlights:\n" + "\n".join(f"- {line}" for line in posting.highlights)
    return text


def build_extraction_messages(
    role: str, location: str, postings: Sequence[Posting]
) -> list[BaseMessage]:
    """The extraction conversation for one batch: fixed rules, then the postings in order."""
    header = f"Search: {role} in {location}. {len(postings)} postings follow.\n\n"
    body = "\n\n".join(_format_posting(posting) for posting in postings)
    return [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=header + body)]
