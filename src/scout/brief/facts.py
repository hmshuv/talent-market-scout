"""The fact sheet: every figure the brief may quote, flattened and formatted for display.

Why: the write_brief model sees ONLY this sheet (plus the request and warnings), so it has no
other source of numbers. Each fact carries the evidence and confidence an insight built on it
will get, so code, not the model, decides what backs a sentence. Facts are grouped by the
question they answer (volume, freshness, employers, ...), so the brief can be held to one
insight per question. A metric below its coverage floor is left off the sheet and reported as
a data gap; one with under 30% coverage stays on it at Low confidence with its caveat.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from scout.analysis.coverage import cap, repeat_employers
from scout.analysis.scoring import (
    FAVOURABLE_BELOW,
    HARD_TO_FILL_FROM,
    level_for,
    skills_confidence,
)
from scout.brief.money import format_money, percent, score_text
from scout.schemas import (
    Counted,
    CoverageKey,
    DemandMetrics,
    Dimension,
    EvidenceSource,
    MarketMetrics,
    MetricConfidence,
    OutlookSignal,
    PayMetrics,
    SkillMetrics,
)

TOP_EMPLOYER_FACTS = 5
"""The same five the top-5 share is computed over, so the named list and the share agree."""
TOP_SKILL_FACTS = 8
"""Matches the 8 lead skills a brief may recommend."""
MIN_SKILL_MENTIONS = 2
"""A skill named in a single posting is an anecdote, not something the market asks for."""


class Fact(BaseModel):
    """One quotable figure: its display text, the postings behind it and their confidence."""

    key: str
    group: str = Field(description="The question it answers; one insight per group.")
    dimension: Dimension
    text: str = Field(description="Display form, e.g. 'SQL: in 4 of 12 postings that list skills'.")
    evidence_ids: list[str]
    confidence: MetricConfidence
    source: EvidenceSource = "postings"
    market_total: int | None = None
    query: str | None = None
    directional: bool = Field(
        default=False, description="Under 30% coverage: quotable only with its caveat."
    )


FactSheet = dict[str, Fact]


class _Sheet:
    """Collects one run's facts, capping each family's confidence by its coverage."""

    def __init__(self, metrics: MarketMetrics) -> None:
        self.metrics = metrics
        self.facts: list[Fact] = []

    def reported(self, key: CoverageKey) -> bool:
        found = self.metrics.coverage.get(key)
        return found is not None and found.eligible

    def add(self, fact: Fact, coverage_key: CoverageKey | None = None) -> None:
        coverage = self.metrics.coverage.get(coverage_key) if coverage_key else None
        update = {
            "confidence": cap(fact.confidence, coverage),
            "directional": coverage is not None and coverage.demoted,
        }
        self.facts.append(fact.model_copy(update=update))


def _sample_confidence(n: int, what: str) -> MetricConfidence:
    return MetricConfidence(level=level_for(n), reason=f"{n} {what}")


def _share_text(item: Counted, base: int, of: str) -> str:
    return f"{item.label}: {item.count} of {base} {of} ({percent(item.share)})"


def _volume(sheet: _Sheet, demand: DemandMetrics, confidence: MetricConfidence) -> None:
    """Adzuna's total first when there is one: '211 listed; 50 analysed' says both."""
    n = demand.relevant_count
    if demand.market_size is not None and demand.market_query:
        sheet.add(
            Fact(
                key="demand.market_total",
                text=f"{demand.market_size} ads listed on Adzuna; {n} analysed",
                evidence_ids=demand.evidence_ids,
                source="api_count",
                market_total=demand.market_size,
                query=demand.market_query,
                group="volume",
                dimension="demand",
                confidence=confidence,
            )
        )
    sheet.add(
        Fact(
            key="demand.relevant_count",
            text=f"{n} relevant postings analysed",
            evidence_ids=demand.evidence_ids,
            group="volume",
            dimension="demand",
            confidence=confidence,
        )
    )


def _freshness(sheet: _Sheet, demand: DemandMetrics) -> None:
    n = demand.dated_count
    for window in demand.posted_within:
        label = window.model_copy(update={"label": f"posted in the {window.label}"})
        fact = Fact(
            key=f"demand.posted_{window.label.replace(' ', '_')}",
            group="freshness",
            dimension="demand",
            text=_share_text(label, n, "dated postings"),
            evidence_ids=window.evidence_ids,
            confidence=_sample_confidence(n, "dated postings"),
        )
        sheet.add(fact, "posting_age")


def _employers(sheet: _Sheet, demand: DemandMetrics, confidence: MetricConfidence) -> None:
    n = demand.relevant_count
    top_ids = [pid for item in demand.top_employers for pid in item.evidence_ids]
    texts = {
        "demand.unique_employers": (
            f"{demand.unique_employers} distinct employers across {n} postings",
            demand.evidence_ids,
        ),
        "demand.top5_employer_share": (
            f"the top {len(demand.top_employers)} employers hold {len(top_ids)} of {n} "
            f"postings ({percent(demand.top5_employer_share)})",
            top_ids,
        ),
    }
    for key, (text, ids) in texts.items():
        fact = Fact(
            key=key,
            group="employers",
            dimension="demand",
            text=text,
            evidence_ids=ids,
            confidence=confidence,
        )
        sheet.add(fact, "employer")
    if not sheet.reported("top_employers"):
        return
    for i, item in enumerate(repeat_employers(demand)[:TOP_EMPLOYER_FACTS]):
        fact = Fact(
            key=f"demand.top_employers[{i}]",
            text=_share_text(item, n, "postings"),
            evidence_ids=item.evidence_ids,
            confidence=_sample_confidence(n, "postings"),
            group="employers",
            dimension="demand",
        )
        sheet.add(fact, "employer")


def _seniority(sheet: _Sheet, demand: DemandMetrics, stated: int) -> None:
    """Shown so the brief can explain a pay median pulled up (or down) by one level."""
    top = demand.dominant_seniority
    if top is None:
        return
    label = top.model_copy(update={"label": f"{top.label} level"})
    fact = Fact(
        key="demand.dominant_seniority",
        group="seniority",
        dimension="demand",
        text=_share_text(label, stated, "postings that state a level"),
        evidence_ids=top.evidence_ids,
        confidence=_sample_confidence(stated, "postings that state a level"),
    )
    sheet.add(fact, "seniority")


def _work_mode(sheet: _Sheet, demand: DemandMetrics) -> None:
    stated = [item for item in demand.work_mode_mix if item.label != "any"]
    base = sum(item.count for item in stated)
    for i, item in enumerate(stated):
        shared = item.model_copy(update={"share": item.count / base})
        fact = Fact(
            key=f"demand.work_mode[{i}]",
            group="work_mode",
            dimension="demand",
            text=_share_text(shared, base, "postings that state a mode"),
            evidence_ids=item.evidence_ids,
            confidence=_sample_confidence(base, "postings that state a mode"),
        )
        sheet.add(fact, "work_mode")


def _disclosure(sheet: _Sheet, pay: PayMetrics, relevant: int) -> None:
    """Every analysed posting either states pay or not, so this fact is never a data gap."""
    fact = Fact(
        key="salary.disclosure",
        group="pay_disclosure",
        dimension="compensation",
        text=f"{pay.disclosed_count} of {relevant} postings ({percent(pay.disclosure_rate)}) "
        "state a salary",
        evidence_ids=pay.disclosed_ids,
        confidence=_sample_confidence(relevant, "postings checked for pay"),
    )
    sheet.add(fact)


def _pay_level(sheet: _Sheet, pay: PayMetrics, confidence: MetricConfidence) -> None:
    """Tagged with pay coverage so a thin band is marked directional (cap is idempotent)."""
    if pay.median is None or pay.p25 is None or pay.p75 is None:
        return
    p25, median, p75 = (format_money(v, pay.currency) for v in (pay.p25, pay.median, pay.p75))
    figures = {
        "salary.median": f"median annual pay {median}",
        "salary.p25": f"lower quartile {p25}",
        "salary.p75": f"upper quartile {p75}",
        "salary.range": f"middle 50% of salaries {p25} to {p75}",
    }
    for key, text in figures.items():
        fact = Fact(
            key=key,
            group="pay_level",
            dimension="compensation",
            text=f"{text}, from {pay.sample_size} stated salaries",
            evidence_ids=pay.evidence_ids,
            confidence=confidence,
        )
        sheet.add(fact, "pay")


def ranked_skills(skills: SkillMetrics) -> list[Counted]:
    """The skills a brief may name: the top ones, each asked for by 2+ postings."""
    top = skills.top_skills[:TOP_SKILL_FACTS]
    return [item for item in top if item.count >= MIN_SKILL_MENTIONS]


def _skills(sheet: _Sheet, skills: SkillMetrics) -> None:
    """Shares are over postings that list skills: 'SQL: in 4 of 12 postings that list skills'."""
    n = skills.with_skills_count
    listing = Fact(
        key="skills.listing_count",
        text=f"{n} of {skills.analysed_count} postings list skills",
        evidence_ids=skills.with_skills_ids,
        confidence=_sample_confidence(n, "postings list skills"),
        group="skills",
        dimension="skills",
    )
    sheet.add(listing, "skills")
    for i, item in enumerate(ranked_skills(skills)):
        fact = Fact(
            key=f"skills.top[{i}]",
            text=f"{item.label}: in {item.count} of {n} postings that list skills "
            f"({percent(item.share)})",
            evidence_ids=item.evidence_ids,
            confidence=skills_confidence(skills.model_copy(update={"top_skills": [item]})),
            group="skills",
            dimension="skills",
        )
        sheet.add(fact, "skills")


def build_facts(metrics: MarketMetrics) -> FactSheet:
    """Every quotable fact whose metric clears its coverage floor, keyed by metric_key."""
    sheet = _Sheet(metrics)
    demand, pay = metrics.demand, metrics.pay
    _volume(sheet, demand, metrics.confidence["demand"])
    if sheet.reported("posting_age"):
        _freshness(sheet, demand)
    if sheet.reported("employer"):
        _employers(sheet, demand, metrics.confidence["demand"])
    if sheet.reported("seniority"):
        _seniority(sheet, demand, metrics.coverage["seniority"].with_data)
    if sheet.reported("work_mode"):
        _work_mode(sheet, demand)
    if demand.relevant_count:
        _disclosure(sheet, pay, demand.relevant_count)
    if sheet.reported("pay"):
        _pay_level(sheet, pay, metrics.confidence["compensation"])
    if sheet.reported("skills"):
        _skills(sheet, metrics.skills)
    return {fact.key: fact for fact in sheet.facts}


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
        if signal.difficulty is None:
            lines.append(f"- {signal.name} (not scored): {signal.explanation}")
            continue
        shown = signal_value(signal)
        push = _direction(signal.difficulty)
        lines.append(f"- {signal.name} ({shown}; {push}): {signal.explanation}")
    return lines


def _direction(difficulty: float) -> str:
    """Which way a signal pushes, in words, so the reason can't read it backwards (a real draft
    called a 22% top-5 share 'moderate concentration' though that spread makes hiring harder)."""
    if difficulty >= HARD_TO_FILL_FROM:
        return "makes hiring harder"
    if difficulty < FAVOURABLE_BELOW:
        return "makes hiring easier"
    return "neutral"
