"""The fact sheet: every figure the brief may quote, flattened and formatted for display.

Why: the write_brief model sees ONLY this sheet (plus the request and warnings), so it has no
other source of numbers. Each fact carries the evidence and confidence an insight built on it
will get, so code, not the model, decides what backs a sentence. A metric whose coverage is
below 30% of analysed postings is left off the sheet and reported as a data gap instead.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from scout.analysis.scoring import level_for, skills_confidence
from scout.brief.money import format_money, percent, score_text
from scout.schemas import (
    Counted,
    DemandMetrics,
    Dimension,
    EvidenceSource,
    MarketMetrics,
    MetricConfidence,
    OutlookSignal,
    PayMetrics,
    SkillMetrics,
)

TOP_EMPLOYER_FACTS = 3
"""Three named employers is enough to show who is hiring; the top-5 share covers the rest."""
TOP_SKILL_FACTS = 8
"""Matches the 8 lead skills a brief may recommend."""


class Fact(BaseModel):
    """One quotable figure: its display text, the postings behind it and their confidence."""

    key: str
    dimension: Dimension
    text: str = Field(description="Display form, e.g. 'SQL: in 4 of 12 postings that list skills'.")
    evidence_ids: list[str]
    confidence: MetricConfidence
    source: EvidenceSource = "postings"
    market_total: int | None = None
    query: str | None = None


FactSheet = dict[str, Fact]


def _sample_confidence(n: int, what: str) -> MetricConfidence:
    return MetricConfidence(level=level_for(n), reason=f"{n} {what}")


def _share_fact(key: str, dimension: Dimension, item: Counted, base: int, of: str) -> Fact:
    """'<label>: <count> of <base> <of> (<share>)', confidence from the base sample."""
    text = f"{item.label}: {item.count} of {base} {of} ({percent(item.share)})"
    return Fact(
        key=key,
        dimension=dimension,
        text=text,
        evidence_ids=item.evidence_ids,
        confidence=_sample_confidence(base, of),
    )


def _volume_facts(demand: DemandMetrics, confidence: MetricConfidence) -> list[Fact]:
    n = demand.relevant_count
    facts = [
        Fact(
            key="demand.relevant_count",
            dimension="demand",
            text=f"{n} relevant postings analysed",
            evidence_ids=demand.evidence_ids,
            confidence=confidence,
        )
    ]
    if demand.market_size is not None and demand.market_query:
        facts.append(
            Fact(
                key="demand.market_total",
                dimension="demand",
                text=f"{demand.market_size} ads listed on Adzuna; {n} analysed",
                evidence_ids=demand.evidence_ids,
                confidence=confidence,
                source="api_count",
                market_total=demand.market_size,
                query=demand.market_query,
            )
        )
    return facts


def _freshness_facts(demand: DemandMetrics) -> list[Fact]:
    n = demand.dated_count
    return [
        _share_fact(
            f"demand.posted_{window.label.replace(' ', '_')}",
            "demand",
            window.model_copy(update={"label": f"posted in the {window.label}"}),
            n,
            "dated postings",
        )
        for window in demand.posted_within
    ]


def _employer_facts(demand: DemandMetrics, confidence: MetricConfidence) -> list[Fact]:
    n = demand.relevant_count
    top5_ids = [pid for item in demand.top_employers for pid in item.evidence_ids]
    facts = [
        Fact(
            key="demand.unique_employers",
            dimension="demand",
            text=f"{demand.unique_employers} distinct employers across {n} postings",
            evidence_ids=demand.evidence_ids,
            confidence=confidence,
        ),
        Fact(
            key="demand.top5_employer_share",
            dimension="demand",
            text=f"the top {len(demand.top_employers)} employers hold {len(top5_ids)} of {n} "
            f"postings ({percent(demand.top5_employer_share)})",
            evidence_ids=top5_ids,
            confidence=confidence,
        ),
    ]
    facts += [
        _share_fact(f"demand.top_employers[{i}]", "demand", item, n, "postings")
        for i, item in enumerate(demand.top_employers[:TOP_EMPLOYER_FACTS])
    ]
    return facts


def _seniority_facts(demand: DemandMetrics, stated: int) -> list[Fact]:
    """Shown so the brief can explain a pay median pulled up (or down) by one level."""
    top = demand.dominant_seniority
    if top is None:
        return []
    label = top.model_copy(update={"label": f"{top.label} level"})
    return [
        _share_fact(
            "demand.dominant_seniority", "demand", label, stated, "postings that state a level"
        )
    ]


def _work_mode_facts(demand: DemandMetrics) -> list[Fact]:
    stated = [item for item in demand.work_mode_mix if item.label != "any"]
    base = sum(item.count for item in stated)
    shares = [item.model_copy(update={"share": item.count / base}) for item in stated]
    return [
        _share_fact(f"demand.work_mode[{i}]", "demand", item, base, "postings that state a mode")
        for i, item in enumerate(shares)
    ]


def _disclosure_fact(pay: PayMetrics, relevant: int) -> Fact:
    """Every analysed posting either states pay or not, so this fact is never a data gap."""
    return Fact(
        key="salary.disclosure",
        dimension="compensation",
        text=f"{pay.disclosed_count} of {relevant} postings ({percent(pay.disclosure_rate)}) "
        "state a salary",
        evidence_ids=pay.disclosed_ids,
        confidence=_sample_confidence(relevant, "postings checked for pay"),
    )


def _pay_facts(pay: PayMetrics, confidence: MetricConfidence) -> list[Fact]:
    if pay.median is None or pay.p25 is None or pay.p75 is None:
        return []
    n = pay.sample_size
    figures = {
        "salary.median": f"median annual pay {format_money(pay.median, pay.currency)}",
        "salary.p25": f"lower quartile {format_money(pay.p25, pay.currency)}",
        "salary.p75": f"upper quartile {format_money(pay.p75, pay.currency)}",
        "salary.range": f"middle half of salaries {format_money(pay.p25, pay.currency)} to "
        f"{format_money(pay.p75, pay.currency)}",
    }
    return [
        Fact(
            key=key,
            dimension="compensation",
            text=f"{text}, from {n} stated salaries",
            evidence_ids=pay.evidence_ids,
            confidence=confidence,
        )
        for key, text in figures.items()
    ]


def _skill_facts(skills: SkillMetrics) -> list[Fact]:
    """Shares are over postings that list skills: 'SQL: in 4 of 12 postings that list skills'."""
    n = skills.with_skills_count
    facts = [
        Fact(
            key="skills.listing_count",
            dimension="skills",
            text=f"{n} of {skills.analysed_count} postings list skills",
            evidence_ids=skills.with_skills_ids,
            confidence=_sample_confidence(n, "postings list skills"),
        )
    ]
    for i, item in enumerate(skills.top_skills[:TOP_SKILL_FACTS]):
        facts.append(
            Fact(
                key=f"skills.top[{i}]",
                dimension="skills",
                text=f"{item.label}: in {item.count} of {n} postings that list skills "
                f"({percent(item.share)})",
                evidence_ids=item.evidence_ids,
                confidence=skills_confidence(skills.model_copy(update={"top_skills": [item]})),
            )
        )
    return facts


def build_facts(metrics: MarketMetrics) -> FactSheet:
    """Every quotable fact whose metric has enough coverage, keyed by metric_key."""
    demand, pay, skills = metrics.demand, metrics.pay, metrics.skills
    eligible = {key for key, c in metrics.coverage.items() if c.eligible}
    demand_conf = metrics.confidence["demand"]
    facts = _volume_facts(demand, demand_conf)
    if "posting_age" in eligible:
        facts += _freshness_facts(demand)
    if "employer" in eligible:
        facts += _employer_facts(demand, demand_conf)
    if "seniority" in eligible:
        facts += _seniority_facts(demand, metrics.coverage["seniority"].with_data)
    if "work_mode" in eligible:
        facts += _work_mode_facts(demand)
    if demand.relevant_count:
        facts.append(_disclosure_fact(pay, demand.relevant_count))
    if "pay" in eligible:
        facts += _pay_facts(pay, metrics.confidence["compensation"])
    if "skills" in eligible:
        facts += _skill_facts(skills)
    return {fact.key: fact for fact in facts}


def signal_value(signal: OutlookSignal) -> str:
    """A signal's value as the brief shows it: ads, a share, or the pay spread ratio."""
    value = signal.value or 0.0
    if signal.name == "market_size":
        return f"{round(value)} ads"
    if signal.name == "pay_spread":
        return f"IQR/median {value:.2f}"
    return percent(value)


def outlook_lines(metrics: MarketMetrics) -> list[str]:
    """The outlook as the model sees it: label and score by code, then each signal."""
    outlook = metrics.outlook
    if outlook.score is None or outlook.label is None:
        return ["Outlook: not scored (no signal had enough data)."]
    lines = [
        f"Label (decided by code): {outlook.label}; score {score_text(outlook.score)} of 1. "
        f"{outlook.cutoffs}",
        f"Confidence: {outlook.confidence.level} ({outlook.confidence.reason}).",
    ]
    for signal in outlook.signals:
        shown = "not scored" if signal.difficulty is None else signal_value(signal)
        lines.append(f"- {signal.name} ({shown}): {signal.explanation}")
    return lines
