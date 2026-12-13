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

from scout.analysis.coverage import MIN_POSTINGS_WITH_DATA, cap, repeat_employers
from scout.analysis.scoring import (
    describe_label,
    level_for,
    skills_confidence,
)
from scout.brief.money import format_money, pay_noun, percent
from scout.schemas import (
    ChannelMetrics,
    ConversionMetrics,
    Counted,
    CoverageKey,
    DemandMetrics,
    Dimension,
    EvidenceSource,
    MarketMetrics,
    MetricConfidence,
    PayMetrics,
    SkillMetrics,
)

TOP_EMPLOYER_FACTS = 5
"""The same five the top-5 share is computed over, so the named list and the share agree."""
TOP_SKILL_FACTS = 8
"""The skills an insight may name: enough to describe the market without listing noise."""
MIN_SKILL_MENTIONS = 2
"""A skill named in a single posting is an anecdote, not something the market asks for."""
MAX_LEAD_SKILLS = 5
"""An ad that leads with more than five skills reads as a wish list and deters applicants."""
MIN_LEAD_SKILL_SHARE = 0.15
"""A skill fewer than 15% of skill-listing postings ask for is a niche extra, not a lead."""
TOP_CHANNEL_FACTS = 3
"""Three boards say where most ads are; a longer list is the run notes' publisher mix."""
MIN_CHANNEL_POSTINGS = 2
"""A board that carried one ad is where one employer posted, not where competitors are."""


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
    complement: str | None = Field(
        default=None,
        description="The same share counted the other way, e.g. '21 of 59 dated postings "
        "(36%)' for '38 of 59 posted in the last 14 days (64%)': a correct 'not' sentence "
        "('36% are older') is then grounded. Allowed as figures, not shown as a fact.",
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


def complement(count: int, base: int, of: str) -> str | None:
    """'21 of 59 dated postings (36%)': the postings a share leaves out, computed here so
    the model never subtracts. None when nothing is left out (or there is no base)."""
    rest = base - count
    if base <= 0 or rest <= 0:
        return None
    return f"{rest} of {base} {of} ({percent(rest / base)})"


def _volume(sheet: _Sheet, demand: DemandMetrics, confidence: MetricConfidence) -> None:
    """Adzuna's total first when there is one: '211 listed; 50 analysed' says both."""
    n = demand.relevant_count
    if demand.market_size is not None and demand.market_query:
        sheet.add(
            Fact(
                key="demand.market_total",
                text=f"{demand.market_size} live ads listed on Adzuna; {n} analysed",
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
            text=f"{n} job ads analysed",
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
            complement=complement(window.count, n, "dated postings"),
        )
        sheet.add(fact, "posting_age")


def _employers(sheet: _Sheet, demand: DemandMetrics, confidence: MetricConfidence) -> None:
    n = demand.relevant_count
    top_ids = [pid for item in demand.top_employers for pid in item.evidence_ids]
    texts = {
        "demand.unique_employers": (
            f"{demand.unique_employers} distinct employers across {n} postings",
            demand.evidence_ids,
            None,
        ),
        "demand.top5_employer_share": (
            f"the top {len(demand.top_employers)} employers hold {len(top_ids)} of {n} "
            f"postings ({percent(demand.top5_employer_share)})",
            top_ids,
            complement(len(top_ids), n, "postings"),
        ),
    }
    for key, (text, ids, rest) in texts.items():
        fact = Fact(
            key=key,
            group="employers",
            dimension="demand",
            text=text,
            evidence_ids=ids,
            confidence=confidence,
            complement=rest,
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
        complement=complement(top.count, stated, "postings that state a level"),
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
            complement=complement(item.count, base, "postings that state a mode"),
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
        complement=complement(pay.disclosed_count, relevant, "postings"),
    )
    sheet.add(fact)


def _pay_level(sheet: _Sheet, pay: PayMetrics, confidence: MetricConfidence) -> None:
    """Tagged with pay coverage so a thin band is marked directional (cap is idempotent)."""
    if pay.median is None or pay.p25 is None or pay.p75 is None:
        return
    shown = (format_money(v, pay.currency, pay.period) for v in (pay.p25, pay.median, pay.p75))
    p25, median, p75 = shown
    figures = {
        "salary.median": f"median {pay_noun(pay.period)} {median}",
        "salary.p25": f"low end of the typical pay range {p25}",
        "salary.p75": f"high end of the typical pay range {p75}",
        "salary.range": f"typical pay range (middle half of salaries) {p25} to {p75}",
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


def lead_skill_options(skills: SkillMetrics) -> list[Counted]:
    """The skills an ad may lead with: ranked skills in >= 15% of skill-listing postings,
    at most five, most asked first."""
    common = [i for i in ranked_skills(skills) if i.share >= MIN_LEAD_SKILL_SHARE]
    return common[:MAX_LEAD_SKILLS]


def _basis_noun(skills: SkillMetrics) -> str:
    return "full-text postings" if skills.basis == "full_text" else "postings"


def _skills(sheet: _Sheet, skills: SkillMetrics) -> None:
    """Shares are over postings that list skills: 'SQL: in 4 of 12 postings that list skills'."""
    n = skills.with_skills_count
    listing = Fact(
        key="skills.listing_count",
        text=f"{n} of {skills.analysed_count} {_basis_noun(skills)} list skills",
        evidence_ids=skills.with_skills_ids,
        confidence=_sample_confidence(n, "postings list skills"),
        group="skills",
        dimension="skills",
        complement=complement(n, skills.analysed_count, _basis_noun(skills)),
    )
    sheet.add(listing, "skills")
    for i, item in enumerate(ranked_skills(skills)):
        fact = Fact(
            key=f"skills.top[{i}]",
            text=f"{item.label}: in {item.count} of {n} postings that list skills "
            f"({percent(item.share)})",
            evidence_ids=item.evidence_ids,
            confidence=skills_confidence(skills, item),
            group="skills",
            dimension="skills",
        )
        sheet.add(fact, "skills")


def named_boards(channels: ChannelMetrics) -> list[Counted]:
    """The boards a brief may name: the top three, each carrying 2+ of the ads."""
    top = channels.boards[:TOP_CHANNEL_FACTS]
    return [item for item in top if item.count >= MIN_CHANNEL_POSTINGS]


def _channels(sheet: _Sheet, channels: ChannelMetrics) -> None:
    """'LinkedIn: 12 of 40 ads whose job board is named (30%)', over JSearch's named boards
    only (scout.analysis.channels says why Adzuna is not a board)."""
    n = channels.named_count
    for i, item in enumerate(named_boards(channels)):
        fact = Fact(
            key=f"channels.top[{i}]",
            group="channels",
            dimension="demand",
            text=_share_text(item, n, "ads whose job board is named"),
            evidence_ids=item.evidence_ids,
            confidence=_sample_confidence(n, "ads whose job board is named"),
            complement=complement(item.count, n, "ads whose job board is named"),
        )
        sheet.add(fact, "channels")
    if engine := channels.search_engine:
        sheet.add(
            Fact(
                key="channels.search_engine",
                group="channels",
                dimension="demand",
                text=f"{engine.count} of {channels.analysed_count} ads found through Adzuna, "
                "which does not name the job board",
                evidence_ids=engine.evidence_ids,
                confidence=_sample_confidence(channels.analysed_count, "ads analysed"),
            ),
            "channels",
        )


CONVERSION_KEY = "intern.ppo_mentions"


def _conversion(sheet: _Sheet, conversion: ConversionMetrics) -> None:
    """Intern searches: postings that mention a PPO or full-time conversion. A zero count is
    a finding too ('none of 30 mention one'), so it is stated once the base clears the floor."""
    n, item = conversion.analysed_count, conversion.mentions
    if n < MIN_POSTINGS_WITH_DATA:
        return
    noun = "full-text postings" if conversion.basis == "full_text" else "postings"
    sheet.add(
        Fact(
            key=CONVERSION_KEY,
            group="conversion",
            dimension="demand",
            text=f"{item.count} of {n} {noun} ({percent(item.share)}) {item.label}",
            evidence_ids=item.evidence_ids,
            confidence=_sample_confidence(n, f"{noun} checked for a PPO"),
            complement=complement(item.count, n, noun),
        )
    )


def quotable_texts(facts: FactSheet) -> list[str]:
    """Every text whose figures a draft may quote: each fact with its confidence reason, and
    each share's complement."""
    texts = [f"{fact.text} {fact.confidence.reason}" for fact in facts.values()]
    return texts + [fact.complement for fact in facts.values() if fact.complement]


def _trends(sheet: _Sheet, metrics: MarketMetrics) -> None:
    """Ground a descriptive comparison of two samples without claiming a market change."""
    previous = metrics.previous
    if previous is None:
        return
    demand = metrics.demand
    since = previous.date.date().isoformat()
    confidence = MetricConfidence(
        level="Low", reason="Two search samples. Coverage can change between runs."
    )
    sheet.add(
        Fact(
            key="trend.sample",
            group="trend_sample",
            dimension="demand",
            text=(
                f"Sample comparison since {since}: analysed postings "
                f"{previous.count} to {demand.relevant_count}, unique employers "
                f"{previous.employers} to {demand.unique_employers}."
            ),
            evidence_ids=demand.evidence_ids,
            confidence=confidence,
        )
    )
    if min(previous.count, demand.relevant_count) >= MIN_POSTINGS_WITH_DATA:
        sheet.add(
            Fact(
                key="trend.disclosure",
                group="trend_disclosure",
                dimension="compensation",
                text=(
                    f"Pay disclosure since {since}: {percent(previous.disclosure)} of "
                    f"{previous.count} postings in the previous sample and "
                    f"{percent(metrics.pay.disclosure_rate)} of {demand.relevant_count} now."
                ),
                evidence_ids=demand.evidence_ids,
                confidence=confidence,
            )
        )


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
    if metrics.conversion is not None:
        _conversion(sheet, metrics.conversion)
    if metrics.channels is not None and sheet.reported("channels"):
        _channels(sheet, metrics.channels)
    _trends(sheet, metrics)
    return {fact.key: fact for fact in sheet.facts}


def outlook_lines(metrics: MarketMetrics) -> list[str]:
    """The outlook as the model sees it: the label by code, then each signal with its push.

    No score: it is internal (brief.json keeps it), and a model that never sees it cannot
    quote it. Each signal's push and sentence come from code, so the reason cannot read a
    signal backwards (a real draft called a 22% top-5 share 'moderate concentration').
    """
    outlook = metrics.outlook
    if outlook.score is None or outlook.label is None:
        return ["Outlook: not scored (no signal had enough data)."]
    lines = [
        f"Label (decided by code): {describe_label(outlook.label, outlook.lean)}.",
        f"Confidence: {outlook.confidence.level} ({outlook.confidence.reason}).",
    ]
    for signal in outlook.signals:
        if signal.direction is None:
            lines.append(f"- {signal.name}: {signal.explanation}")  # "Not scored: ..."
            continue
        push = "neutral" if signal.direction == "neutral" else f"makes hiring {signal.direction}"
        lines.append(f"- {signal.name} ({push}): {signal.explanation}")
    return lines
