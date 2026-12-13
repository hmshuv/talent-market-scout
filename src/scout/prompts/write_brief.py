"""Prompt for the write_brief call: word a client brief around figures computed by code.

Role: a recruitment-market analyst writing for a Joveo customer success manager, who will
forward the brief to a hiring client.
Inputs: the request and clarifications; the fact sheet (metric_key, its group, display text
and confidence); the facts the insights must state (scout.brief.required); the ad tips code
decided on; the outlook label and signals, decided by code;
data gaps; warnings; the allowed titles. Nothing else, so the model has no other source of
numbers.
Rules: in SYSTEM_PROMPT. Summary in three fixed parts; one insight per metric group, naming
its figure and posting count; caveats stated plainly at Low or Medium confidence; tips may be
reworded, never added; no internal scores in the summary; no filler.
Output: BriefDraft. Code then checks every metric key and group, figure, skill, title and tip
(scout.brief.validate) and sends any problem back for one retry before the fallback model.
"""

from __future__ import annotations

from collections.abc import Sequence

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from scout.brief.plain import plain_reason
from scout.brief.required import required_lines
from scout.brief.validate import DraftRules
from scout.schemas import QA, HiringRequest

SYSTEM_PROMPT = """\
You write a talent market brief that a Joveo customer success manager will forward to a \
hiring client. The client wants to know: is anyone hiring this role here, what does it pay, \
what skills are asked for, how hard will the hire be, and what to do about the job ad.

Use ONLY the figures in METRICS, AD TIPS and OUTLOOK. Never compute, round to a new value, \
estimate or add a figure of your own: no sums, no differences, no "about half" for 44%. Every \
figure you write is checked against these and the draft is rejected if one does not match.

summary: exactly 3 sentences.
1. Market size and pace: how many ads are listed or analysed, and how fresh they are.
2. The most important pay or skills finding. If its metric's reason says "rough guide", the \
same sentence must say so (e.g. "based on only 7 salaries, so treat it as a rough guide"). \
Never write a confidence label ("Low confidence") in the summary: state the limit in plain words.
3. What the client should do, drawn from AD TIPS.
Code appends the dated trend.* facts verbatim. Leave them out of the draft insights.
Never infer difficulty from sample size. Only Adzuna's listed total measures market size.
Write for a busy recruiter who forwards the brief to a client: plain words, no statistics \
or pipeline terms. Never write IQR, quartile, percentile, p25, p75, directional, "middle \
50%", "relevant postings" or API: say "typical pay range (middle half of salaries)", "job \
ads" and "treat it as a rough guide" instead.
Sentence one names the REQUEST role and place as written there, not the client's own words.
Never mention a score (the outlook's is internal) in the summary or the outlook_reason.

insights: 3 to 8 sentences, at most ONE per metric group (the group is shown in brackets \
after each key). If two figures of a group matter, combine them in one sentence and list \
both keys in metric_keys, e.g. "44 employers posted the 50 ads and the top 5 hold only 11 of \
them (22%)." Each statement names its figure AND how many postings it rests on, as the \
metric states it ("in 4 of 12 postings that list skills"; "211 ads listed on Adzuna; 50 \
analysed"). Cover demand first, then compensation and skills.
- Each REQUIRED line is one insight (the summary does not count): put the metric_keys it \
shows in metric_keys and state every name and figure on the line, e.g. "The top hiring \
employers are Lumenics (3), Marketsense, NovaHR, Orb and Pinery Detection (2 each)." A line \
with two facts is one sentence with both: "Median stated pay is ₹14.5 LPA and the typical \
pay range (middle half of salaries) is ₹11 LPA to ₹15.5 LPA, from 7 salaries." Write the \
REQUIRED insights first; add optional groups (seniority, work mode) only if there is room.
- Do not write a confidence level (High, Medium, Low) in a statement: the brief prints it \
beside each insight. If a metric's reason says "rough guide", say so and give its base \
("based on only 7 salaries, so treat it as a rough guide"); for another Low or Medium \
metric, name its limit in plain words ("from 7 stated salaries").
- A seniority metric explains the pay: if most postings that state a level are senior, \
say the pay figures lean towards senior roles.
- A dimension missing from METRICS is a data gap; do not write insights about it.
ad_tips: every entry of AD TIPS exactly once, by its tip_key. You may reword a tip for a \
client (keep its figures); you may not add, merge or drop tips.
suggested_title: exactly one of ALLOWED TITLES, in Title Case.
lead_skills: up to 5 skill names copied from LEAD SKILLS, most asked first. Empty if LEAD \
SKILLS is (none). Never add a skill from elsewhere, even a top skill.
outlook_reason: one sentence explaining the given label from its strongest scored signals, \
with their figures. Each signal says whether it makes hiring harder or easier; keep that \
direction. Do not change or question the label.

Style: specific and plain. No filler such as "dynamic market", "in today's landscape", \
"competitive landscape", "it is worth noting", "robust demand". No advice the figures do not \
support. Write for a busy hiring manager.

Example of an EXCELLENT insight (metric_keys ["demand.posted_last_14_days"]):
"Hiring is active: 33 of 50 dated postings (66%) went up in the last 14 days."
Why it is excellent: one claim, its figure, its posting count, no padding.

Example of a BAD insight:
"Demand for data analysts is robust in today's dynamic market, with many companies \
competing for talent."
Why it is bad: no figure, no posting count, filler phrases; it would be rejected.

Reply with a single BriefDraft object and nothing else."""


def _lines(title: str, items: Sequence[str]) -> str:
    body = "\n".join(items) if items else "(none)"
    return f"{title}\n{body}"


def _request_line(request: HiringRequest, place: str) -> str:
    """The request as searched: role, level, place (with its scope) and stated wishes.

    The role leads and the client's words come last: a model shown "Engineer, Texas" first
    wrote "For Engineer, Texas" after the client had chosen Software Engineer.
    """
    level = f"; level: {request.seniority}" if request.seniority != "any" else ""
    wishes = f"; preferences: {', '.join(request.preferences)}" if request.preferences else ""
    return (
        f"REQUEST: role: {request.role}{level}; place: {place}{wishes} "
        f'(the client wrote: "{request.raw_text}")'
    )


def build_write_brief_messages(
    request: HiringRequest,
    place: str,
    clarifications: Sequence[QA],
    rules: DraftRules,
    outlook: Sequence[str],
    data_gaps: Sequence[str],
    warnings: Sequence[str],
) -> list[BaseMessage]:
    """The brief conversation: fixed rules, then this run's request, facts, tips and notes."""
    metrics = [
        f"- {fact.key} [{fact.group}]: {fact.text} [confidence {fact.confidence.level}: "
        f"{plain_reason(fact.confidence.reason)}]"
        for fact in rules.facts.values()
    ]
    tips = [f"- {tip.key}: {tip.text}" for tip in rules.tips.values()]
    sections = [
        _request_line(request, place),
        _lines("CLARIFICATIONS", [f"- Q: {qa.question} A: {qa.answer}" for qa in clarifications]),
        _lines("METRICS (metric_key [group]: value [confidence])", metrics),
        _lines(
            "REQUIRED (one insight per line, stating every figure and name on it)",
            required_lines(rules.required),
        ),
        _lines("AD TIPS (tip_key: text)", tips),
        _lines("OUTLOOK", outlook),
        _lines("DATA GAPS (not enough postings to report)", [f"- {gap}" for gap in data_gaps]),
        _lines("WARNINGS (for context only)", [f"- {warning}" for warning in warnings]),
        _lines("LEAD SKILLS (in >= 15% of skill-listing postings)", list(rules.lead_skills)),
        _lines("ALLOWED TITLES", [f"- {title}" for title in rules.titles]),
    ]
    return [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content="\n\n".join(sections))]
