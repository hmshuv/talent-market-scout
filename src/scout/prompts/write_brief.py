"""Prompt for the write_brief call: word a client brief around figures computed by code.

Role: a recruitment-market analyst writing for a Joveo customer success manager, who will
forward the brief to a hiring client.
Inputs: the request and clarifications; the fact sheet (metric_key -> display text, with its
confidence); the outlook label, score and signals, all decided by code; data gaps; warnings;
the allowed titles. Nothing else, so the model has no other source of numbers.
Rules: in SYSTEM_PROMPT. Every insight names its figure and the count of postings behind it;
only fact-sheet figures; caveats stated plainly at Low or Medium confidence; no filler.
Output: BriefDraft. Code then checks every metric_key, figure, skill and title
(scout.brief.validate) and sends any problem back for one retry before the fallback model.
"""

from __future__ import annotations

from collections.abc import Sequence

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from scout.brief.facts import FactSheet
from scout.schemas import QA, HiringRequest

SYSTEM_PROMPT = """\
You write a talent market brief that a Joveo customer success manager will forward to a \
hiring client. The client wants to know: is anyone hiring this role here, what does it pay, \
what skills are asked for, and how hard will the hire be.

Use ONLY the figures in METRICS and OUTLOOK. Never compute, round to a new value, estimate \
or add a figure of your own: no sums, no differences, no "about half" for 44%. Every figure \
you write is checked against the metrics and the draft is rejected if one does not match.

summary: 2 or 3 sentences. Lead with demand, then pay or skills if they are in METRICS, \
then the outlook label.
insights: 3 to 8, each based on ONE metric_key from METRICS (each key at most once). Each \
statement is one sentence that names the figure AND how many postings it rests on, as the \
metric states it (e.g. "in 4 of 12 postings that list skills"; "211 ads listed on Adzuna; \
50 analysed"). Cover demand first, then compensation and skills where METRICS has them.
- If the metric's confidence is Low or Medium, say so in the sentence in plain words, e.g. \
"based on only 7 salaries, so treat it as indicative".
- A seniority metric explains the pay: if most postings that state a level are senior, \
say the median reflects that.
- A dimension missing from METRICS is a data gap; do not write insights about it.
suggested_title: exactly one of ALLOWED TITLES, in Title Case.
lead_skills: up to 8 skill names copied from the skills.top metrics, most asked first. \
Empty if METRICS has no skills.top entries.
outlook_reason: one sentence explaining the given label from its strongest scored signals, \
with their figures. Do not change or question the label.

Style: specific and plain. No filler such as "dynamic market", "in today's landscape", \
"competitive landscape", "it is worth noting", "robust demand". No advice the figures do not \
support. Write for a busy hiring manager.

Example of an EXCELLENT insight (metric_key demand.posted_last_14_days):
"Hiring is active: 33 of 50 dated postings (66%) went up in the last 14 days."
Why it is excellent: one claim, its figure, its posting count, no padding.

Example of a BAD insight:
"Demand for data analysts is robust in today's dynamic market, with many companies \
competing for talent."
Why it is bad: no figure, no posting count, filler phrases; it would be rejected.

Reply with one call to the BriefDraft tool, the only tool available. Do not invent another \
tool name such as write_brief: a call to any other tool is discarded."""


def _lines(title: str, items: Sequence[str]) -> str:
    body = "\n".join(items) if items else "(none)"
    return f"{title}\n{body}"


def build_write_brief_messages(
    request: HiringRequest,
    clarifications: Sequence[QA],
    facts: FactSheet,
    outlook: Sequence[str],
    data_gaps: Sequence[str],
    warnings: Sequence[str],
    titles: Sequence[str],
) -> list[BaseMessage]:
    """The brief conversation: fixed rules, then this run's request, facts and notes."""
    metrics = [
        f"- {fact.key}: {fact.text} [confidence {fact.confidence.level}: {fact.confidence.reason}]"
        for fact in facts.values()
    ]
    sections = [
        f'REQUEST: "{request.raw_text}" (role: {request.role}; location: {request.location})',
        _lines("CLARIFICATIONS", [f"- Q: {qa.question} A: {qa.answer}" for qa in clarifications]),
        _lines("METRICS (metric_key: value [confidence])", metrics),
        _lines("OUTLOOK", outlook),
        _lines("DATA GAPS (not enough postings to report)", [f"- {gap}" for gap in data_gaps]),
        _lines("WARNINGS (for context only)", [f"- {warning}" for warning in warnings]),
        _lines("ALLOWED TITLES", [f"- {title}" for title in titles]),
    ]
    return [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content="\n\n".join(sections))]
