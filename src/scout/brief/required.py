"""The facts every brief must state in its insights, when the run has them.

Why: the assignment fixes the minimum a brief answers. Demand: how many relevant postings,
how recent, and who is hiring. Pay: the median, the typical range and how many ads state pay.
Skills: the most requested ones. A model left to choose 3-8 insights sometimes drops one (a
real draft skipped the employers), so code lists what this run can support and rejects a
draft that leaves any of it out. A fact below its floor is not required: it is a data gap.
Only insights count; the summary repeats, it does not cover.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from scout.analysis.coverage import repeat_employers
from scout.brief.facts import CONVERSION_KEY, TOP_EMPLOYER_FACTS, FactSheet, ranked_skills
from scout.brief.grounding import allowed_values, figure_values, matches
from scout.brief.money import percent, short_money
from scout.schemas import InsightDraft, MarketMetrics

REQUIRED_SKILLS = 3
"""'Most requested skills' is plural: the top three that clear the brief's skill floor."""

_APOSTROPHES = str.maketrans({"\u2019": "'", "\u2018": "'"})
"""Curly quotes as plain: an employer listed as 'India\u2019s ...' may be written 'India's'."""


@dataclass(frozen=True)
class Requirement:
    """One fact an insight must state, and how a statement shows it."""

    what: str
    group: str
    """Its metric group: required facts of one group share one insight."""
    keys: tuple[str, ...]
    """The insight stating it cites at least one of these metric keys."""
    hint: str
    """The figures to write, as shown to the model and in the problem text."""
    statement: str
    """A plain sentence that meets the requirement: the template brief's wording."""
    names: tuple[str, ...] = ()
    """Each must be named in the statement (employers, skills)."""
    figures: tuple[tuple[str, ...], ...] = ()
    """Each group must be stated: any one of its alternatives (e.g. '66%' or '33')."""


def _listed(hint: str) -> str:
    """'a (3), b (2), c (2)' -> 'a (3), b (2) and c (2)'."""
    head, comma, last = hint.rpartition(", ")
    return f"{head} and {last}" if comma else hint


def _volume(facts: FactSheet, metrics: MarketMetrics) -> list[Requirement]:
    keys = tuple(k for k in ("demand.relevant_count", "demand.market_total") if k in facts)
    if not keys:
        return []
    demand = metrics.demand
    n = str(demand.relevant_count)
    statement = f"{n} job ads were analysed."
    if "demand.market_total" in keys and demand.market_size is not None:
        statement = f"Adzuna lists {demand.market_size} live ads for this search; {statement}"
    return [
        Requirement(
            what="how many job ads were analysed",
            group="volume",
            keys=keys,
            hint=f"{n} postings analysed",
            statement=statement,
            figures=((n,),),
        )
    ]


def _recency(facts: FactSheet, metrics: MarketMetrics) -> list[Requirement]:
    demand = metrics.demand
    fresh = next((c for c in demand.posted_within if c.label == "last 14 days"), None)
    if "demand.posted_last_14_days" not in facts or fresh is None:
        return []
    share = percent(fresh.share)
    counts = f"{fresh.count} of {demand.dated_count}"
    return [
        Requirement(
            what="how recent the postings are",
            group="freshness",
            keys=("demand.posted_last_14_days",),
            hint=f"{counts} ({share}) posted in the last 14 days",
            statement=f"{counts} dated postings ({share}) went up in the last 14 days.",
            figures=((share, str(fresh.count)),),
        )
    ]


def _employers(facts: FactSheet, metrics: MarketMetrics) -> list[Requirement]:
    top = repeat_employers(metrics.demand)[:TOP_EMPLOYER_FACTS]
    keys = tuple(f"demand.top_employers[{i}]" for i in range(len(top)))
    if not top or not all(key in facts for key in keys):
        return []
    hint = ", ".join(f"{item.label} ({item.count})" for item in top)
    return [
        Requirement(
            what="the top hiring employers with their counts",
            group="employers",
            keys=keys,
            hint=hint,
            statement=f"The top hiring employers are {_listed(hint)}.",
            names=tuple(item.label for item in top),
            figures=tuple((str(item.count),) for item in top),
        )
    ]


def _pay(facts: FactSheet, metrics: MarketMetrics) -> list[Requirement]:
    pay = metrics.pay
    found: list[Requirement] = []
    if "salary.median" in facts and pay.median is not None:
        median = short_money(pay.median, pay.currency, pay.period)
        statement = f"Median stated pay is {median}, from {pay.sample_size} salaries."
        found.append(
            Requirement(
                what="the median pay",
                group="pay_level",
                keys=("salary.median",),
                hint=median,
                statement=statement,
                figures=((median,),),
            )
        )
    if "salary.range" in facts and pay.p25 is not None and pay.p75 is not None:
        low, high = (short_money(v, pay.currency, pay.period) for v in (pay.p25, pay.p75))
        found.append(
            Requirement(
                what="the typical pay range",
                group="pay_level",
                keys=("salary.range", "salary.p25", "salary.p75"),
                hint=f"{low} to {high}",
                statement=f"The typical pay range (middle half of salaries) is {low} to {high}.",
                figures=((low,), (high,)),
            )
        )
    if "salary.disclosure" in facts:
        rate = percent(pay.disclosure_rate)
        counts = f"{pay.disclosed_count} of {metrics.demand.relevant_count}"
        found.append(
            Requirement(
                what="the pay disclosure share",
                group="pay_disclosure",
                keys=("salary.disclosure",),
                hint=f"{counts} ({rate}) state pay",
                statement=f"{counts} postings ({rate}) state a salary.",
                figures=((rate, str(pay.disclosed_count)),),
            )
        )
    return found


def _skills(facts: FactSheet, metrics: MarketMetrics) -> list[Requirement]:
    if "skills.top[0]" not in facts:
        return []
    top = ranked_skills(metrics.skills)[:REQUIRED_SKILLS]  # skills.top[i] is ranked_skills[i]
    hint = ", ".join(f"{item.label} ({item.count})" for item in top)
    base = metrics.skills.with_skills_count
    leader = top[0]
    return [
        Requirement(
            what="the most requested skills",
            group="skills",
            keys=tuple(f"skills.top[{i}]" for i in range(len(top))),
            hint=hint,
            statement=f"The most requested skills are {_listed(hint)}, "
            f"of {base} postings that list skills.",
            names=tuple(item.label for item in top),
            figures=((str(leader.count), percent(leader.share)),),
        )
    ]


def _conversion(facts: FactSheet, metrics: MarketMetrics) -> list[Requirement]:
    """Intern searches: the PPO count is what the client asked about, so it must be stated."""
    conversion = metrics.conversion
    if CONVERSION_KEY not in facts or conversion is None:
        return []
    item, n = conversion.mentions, conversion.analysed_count
    share = percent(item.share)
    return [
        Requirement(
            what="how many postings mention a PPO or full-time conversion",
            group="conversion",
            keys=(CONVERSION_KEY,),
            hint=f"{item.count} of {n} ({share})",
            statement=f"{item.count} of {n} postings ({share}) mention a pre-placement offer "
            "(PPO) or conversion to a full-time job.",
            figures=((share, str(item.count)),),
        )
    ]


def required_facts(facts: FactSheet, metrics: MarketMetrics) -> tuple[Requirement, ...]:
    """What this run's insights must state, in brief order: demand, pay, skills, and the PPO
    count on an intern search."""
    found: list[Requirement] = []
    for build in (_volume, _recency, _employers, _pay, _skills, _conversion):
        found += build(facts, metrics)
    return tuple(found)


# ---------------------------------------------------------------------------
# Checking a draft
# ---------------------------------------------------------------------------
def _normal(text: str) -> str:
    return text.translate(_APOSTROPHES).casefold()


def names_in(statement: str, name: str) -> bool:
    """Named by its first word, so 'Lumenics (3)' counts for 'Lumenics GSC IT DC'."""
    words = _normal(name).split()
    if not words:
        return True
    return re.search(rf"(?<!\w){re.escape(words[0])}(?!\w)", _normal(statement)) is not None


def _states(statement: str, alternatives: Sequence[str]) -> bool:
    allowed = allowed_values(alternatives)
    return any(matches(figure, allowed) for _, figure in figure_values(statement))


def _missing(statement: str, requirement: Requirement) -> list[str]:
    absent = [name for name in requirement.names if not names_in(statement, name)]
    absent += [" or ".join(group) for group in requirement.figures if not _states(statement, group)]
    return absent


def required_problems(
    insights: Sequence[InsightDraft], required: Sequence[Requirement]
) -> list[str]:
    """One instruction per required fact the insights leave out or state incompletely."""
    problems: list[str] = []
    for requirement in required:
        citing = [
            (i, d) for i, d in enumerate(insights, 1) if set(d.metric_keys) & set(requirement.keys)
        ]
        gaps = [_missing(d.statement, requirement) for _, d in citing]
        if any(not gap for gap in gaps):
            continue
        if not citing:
            problems.append(
                f"Insights must state {requirement.what} ({requirement.hint}): add an insight "
                f"citing {requirement.keys[0]} in metric_keys; required facts come before "
                "optional ones."
            )
            continue
        number, gap = citing[0][0], gaps[0]
        problems.append(
            f"Insight {number} cites {requirement.what} but leaves out {gap}; "
            f"state {requirement.hint}."
        )
    return problems


def required_lines(required: Sequence[Requirement]) -> list[str]:
    """The REQUIRED section of the write_brief prompt: one line, so one insight, per group.

    Why per group: a line per fact let a model put the median and the disclosure share in one
    insight (two groups) or the median and the typical range in two (one group twice). Only each
    fact's first key is shown: five employer keys broke metric_keys' limit of 4, and assembly
    adds a list's other keys to the evidence anyway.
    """
    groups: dict[str, list[Requirement]] = {}
    for requirement in required:
        groups.setdefault(requirement.group, []).append(requirement)
    lines = []
    for group, members in groups.items():
        facts = " + ".join(f"{r.what}: {r.hint}" for r in members)
        keys = ", ".join(r.keys[0] for r in members)
        lines.append(f"- [{group}] {facts} | metric_keys: {keys}")
    return lines
