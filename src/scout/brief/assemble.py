"""Assembling the MarketBrief in code, from the model's draft or from templates.

Why: design rules 2 and 3. The model contributes sentences only; every insight's confidence,
posting count and evidence ids come from the fact its metric_key names, the salary band
comes from the pay metrics, and run notes come from state. The template path builds the same
brief from the same facts when both models fail, so a run always ends with a brief.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from scout.brief.facts import Fact, FactSheet, signal_value
from scout.brief.money import format_money, score_text
from scout.brief.validate import DraftRules, canonical
from scout.schemas import (
    BriefDraft,
    HiringOutlook,
    Insight,
    MarketBrief,
    MarketMetrics,
    Recommendations,
    RunNotes,
    SalaryBand,
)

TEMPLATE_INSIGHT_KEYS = (
    ("demand.market_total", "demand.relevant_count"),
    ("demand.posted_last_14_days",),
    ("demand.top5_employer_share",),
    ("demand.dominant_seniority",),
    ("salary.median", "salary.disclosure"),
    ("skills.top[0]",),
)
"""The template brief's insights, in order: per slot, the first fact the run has. Demand,
then pay, then the leading skill: fewer and plainer than a written brief, never empty."""
TEMPLATE_LEAD_SKILLS = 5


@dataclass(frozen=True)
class BriefContext:
    """Everything the brief is assembled from, gathered by the write_brief node."""

    role: str
    location: str
    generated_at: datetime
    metrics: MarketMetrics
    rules: DraftRules
    run_notes: RunNotes


def insight_from(fact: Fact, statement: str) -> Insight:
    """The model's sentence; the fact's dimension, confidence and evidence."""
    return Insight(
        dimension=fact.dimension,
        statement=statement.strip(),
        confidence=fact.confidence.level,
        confidence_reason=fact.confidence.reason,
        posting_count=len(fact.evidence_ids),
        evidence_ids=fact.evidence_ids,
        source=fact.source,
        market_total=fact.market_total,
        query=fact.query,
    )


def salary_band(metrics: MarketMetrics) -> SalaryBand | None:
    """The quartiles, if pay has enough coverage; otherwise None and the gap is a run note."""
    pay = metrics.pay
    coverage = metrics.coverage.get("pay")
    if coverage is None or not coverage.eligible or pay.currency is None:
        return None
    if pay.p25 is None or pay.median is None or pay.p75 is None:
        return None
    return SalaryBand(
        currency=pay.currency,
        p25=pay.p25,
        median=pay.median,
        p75=pay.p75,
        sample_size=pay.sample_size,
        disclosure_rate=pay.disclosure_rate,
    )


def hiring_outlook(metrics: MarketMetrics, reason: str) -> HiringOutlook:
    outlook = metrics.outlook
    return HiringOutlook(
        label=outlook.label,
        reason=reason,
        score=outlook.score,
        confidence=outlook.confidence.level,
        confidence_reason=outlook.confidence.reason,
    )


def _brief(
    context: BriefContext,
    summary: str,
    insights: list[Insight],
    recommendations: Recommendations,
    outlook_reason: str,
) -> MarketBrief:
    return MarketBrief(
        role=context.role,
        location=context.location,
        generated_at=context.generated_at,
        summary=summary,
        insights=insights,
        recommendations=recommendations,
        hiring_outlook=hiring_outlook(context.metrics, outlook_reason),
        run_notes=context.run_notes,
    )


def assemble(draft: BriefDraft, context: BriefContext) -> MarketBrief:
    """The brief from a draft that passed draft_problems."""
    rules = context.rules
    insights = [insight_from(rules.facts[i.metric_key], i.statement) for i in draft.insights]
    recommendations = Recommendations(
        suggested_title=" ".join(draft.suggested_title.split()),  # checked against titles
        salary_band=salary_band(context.metrics),
        lead_skills=[canonical(skill, rules.skills) for skill in draft.lead_skills],
    )
    return _brief(context, draft.summary, insights, recommendations, draft.outlook_reason)


# ---------------------------------------------------------------------------
# Template fallback
# ---------------------------------------------------------------------------
def _sentence(text: str) -> str:
    return f"{text[:1].upper()}{text[1:]}."


def _template_insights(facts: FactSheet) -> list[Insight]:
    chosen = [next((facts[k] for k in slot if k in facts), None) for slot in TEMPLATE_INSIGHT_KEYS]
    return [insight_from(fact, _sentence(fact.text)) for fact in chosen if fact is not None]


def _template_summary(context: BriefContext) -> str:
    demand, pay, outlook = context.metrics.demand, context.metrics.pay, context.metrics.outlook
    listed = f" ({demand.market_size} ads listed on Adzuna)" if demand.market_size else ""
    sentences = [
        f"{demand.relevant_count} relevant {context.role} postings in {context.location} "
        f"were analysed{listed}."
    ]
    if salary_band(context.metrics) is not None and pay.median is not None:
        median = format_money(pay.median, pay.currency)
        sentences.append(f"Median annual pay is {median} from {pay.sample_size} stated salaries.")
    if outlook.label is not None and outlook.score is not None:
        score = score_text(outlook.score)
        sentences.append(f"The hiring outlook is {outlook.label} ({score} of 1).")
    else:
        sentences.append("The hiring outlook could not be scored from this sample.")
    return " ".join(sentences)


def _template_outlook_reason(metrics: MarketMetrics) -> str:
    scored = [s for s in metrics.outlook.signals if s.difficulty is not None]
    if not scored:
        return "No outlook signal had enough data to score."
    top = max(scored, key=lambda s: s.weight * (s.difficulty or 0.0))
    name = top.name.replace("_", " ")
    return f"The strongest signal is {name} ({signal_value(top)}): {top.explanation}"


def template_brief(context: BriefContext) -> MarketBrief:
    """A plain brief from the facts alone, for when no model produced a usable draft."""
    rules = context.rules
    recommendations = Recommendations(
        suggested_title=context.role,
        salary_band=salary_band(context.metrics),
        lead_skills=list(rules.skills[:TEMPLATE_LEAD_SKILLS]),
    )
    return _brief(
        context,
        _template_summary(context),
        _template_insights(rules.facts),
        recommendations,
        _template_outlook_reason(context.metrics),
    )
