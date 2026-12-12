"""Assembling the MarketBrief in code, from the model's draft or from templates.

Why: design rules 2 and 3. The model contributes sentences only; every insight's confidence,
posting count and evidence ids come from the facts its metric_keys name, the salary band and
lead skills carry the confidence computed for them, ad tips keep the evidence their rule
found, and run notes come from state. The template path builds the same brief from the same
facts when both models fail, so a run always ends with a brief.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from scout.brief.facts import Fact, FactSheet, signal_value
from scout.brief.money import format_money, percent
from scout.brief.validate import DraftRules, canonical
from scout.schemas import (
    BriefDraft,
    Confidence,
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
    ("salary.median",),
    ("salary.disclosure",),
    ("skills.top[0]",),
)
"""The template brief's insights, in order: per slot, the first fact the run has (one per
metric group). Demand, then pay, then the leading skill: plainer than a written brief."""
TEMPLATE_LEAD_SKILLS = 5
CONFIDENCE_ORDER: tuple[Confidence, ...] = ("Low", "Medium", "High")


@dataclass(frozen=True)
class BriefContext:
    """Everything the brief is assembled from, gathered by the write_brief node."""

    role: str
    location: str
    generated_at: datetime
    metrics: MarketMetrics
    rules: DraftRules
    run_notes: RunNotes


def insight_from(facts: list[Fact], statement: str) -> Insight:
    """The model's sentence over one or more facts of a group: their evidence combined, and
    the weakest of their confidences, so a combined claim is never stated more firmly."""
    ids = list(dict.fromkeys(pid for fact in facts for pid in fact.evidence_ids))
    weakest = min(facts, key=lambda fact: CONFIDENCE_ORDER.index(fact.confidence.level))
    total = next((fact for fact in facts if fact.source == "api_count"), None)
    return Insight(
        dimension=facts[0].dimension,
        statement=statement.strip(),
        confidence=weakest.confidence.level,
        confidence_reason=weakest.confidence.reason,
        posting_count=len(ids),
        evidence_ids=ids,
        source="api_count" if total else "postings",
        market_total=total.market_total if total else None,
        query=total.query if total else None,
    )


def salary_band(metrics: MarketMetrics) -> SalaryBand | None:
    """The quartiles once pay clears its floor (5 salaries), with their capped confidence;
    otherwise None and the gap is a run note."""
    pay = metrics.pay
    coverage = metrics.coverage.get("pay")
    if coverage is None or not coverage.eligible or pay.currency is None:
        return None
    if pay.p25 is None or pay.median is None or pay.p75 is None:
        return None
    confidence = metrics.confidence["compensation"]
    return SalaryBand(
        currency=pay.currency,
        p25=pay.p25,
        median=pay.median,
        p75=pay.p75,
        sample_size=pay.sample_size,
        disclosure_rate=pay.disclosure_rate,
        confidence=confidence.level,
        confidence_reason=confidence.reason,
    )


def _recommendations(context: BriefContext, title: str, skills: list[str]) -> Recommendations:
    confidence = context.metrics.confidence["skills"]
    return Recommendations(
        suggested_title=title,
        salary_band=salary_band(context.metrics),
        lead_skills=skills,
        lead_skills_confidence=confidence.level if skills else None,
        lead_skills_reason=confidence.reason if skills else "",
        ad_tips=list(context.rules.tips.values()),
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
    insights = [
        insight_from([rules.facts[key] for key in i.metric_keys], i.statement)
        for i in draft.insights
    ]
    skills = [canonical(skill, rules.skills) for skill in draft.lead_skills]
    title = " ".join(draft.suggested_title.split())  # checked against the allowed titles
    recommendations = _recommendations(context, title, skills)
    reworded = {tip.tip_key: tip.text.strip() for tip in draft.ad_tips}
    recommendations.ad_tips = [
        tip.model_copy(update={"text": reworded.get(tip.key, tip.text)})
        for tip in recommendations.ad_tips
    ]
    return _brief(context, draft.summary, insights, recommendations, draft.outlook_reason)


# ---------------------------------------------------------------------------
# Template fallback
# ---------------------------------------------------------------------------
def _sentence(text: str) -> str:
    return f"{text[:1].upper()}{text[1:]}."


def _template_insights(facts: FactSheet) -> list[Insight]:
    chosen = [next((facts[k] for k in slot if k in facts), None) for slot in TEMPLATE_INSIGHT_KEYS]
    return [insight_from([fact], _sentence(fact.text)) for fact in chosen if fact is not None]


def _size_and_pace(context: BriefContext) -> str:
    demand = context.metrics.demand
    fresh = next((c for c in demand.posted_within if c.label == "last 14 days"), None)
    size = (
        f"{demand.market_size} {context.role} ads are listed on Adzuna in {context.location}"
        if demand.market_size is not None
        else f"{demand.relevant_count} {context.role} postings in {context.location} were found"
    )
    if fresh is None or not demand.dated_count:
        return f"{size}."
    return (
        f"{size}, and {fresh.count} of the {demand.dated_count} analysed "
        f"({percent(fresh.share)}) went up in the last 14 days."
    )


def _key_finding(context: BriefContext) -> str:
    metrics = context.metrics
    band, pay = salary_band(metrics), metrics.pay
    if band is not None and pay.median is not None:
        median = format_money(pay.median, pay.currency)
        caveat = f"{band.confidence} confidence: {band.confidence_reason}"
        return f"Median stated pay is {median} ({caveat})."
    skills = [f for key, f in context.rules.facts.items() if key.startswith("skills.top[")]
    if skills:
        top = skills[0]
        return f"The most requested skill is {top.text} ({top.confidence.level} confidence)."
    return f"Only {_sentence(context.rules.facts['salary.disclosure'].text)}"


def _template_summary(context: BriefContext) -> str:
    """Market size and pace; the main pay or skills finding with its caveat; the next step."""
    sentences = [_size_and_pace(context)]
    if context.metrics.demand.relevant_count:
        sentences.append(_key_finding(context))
    tips = list(context.rules.tips.values())
    if tips:
        sentences.append(f"Next step: {tips[0].text[:1].lower()}{tips[0].text[1:]}")
    else:
        sentences.append("Use the evidence below to set the ad's title, pay and requirements.")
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
    skills = list(context.rules.skills[:TEMPLATE_LEAD_SKILLS])
    return _brief(
        context,
        _template_summary(context),
        _template_insights(context.rules.facts),
        _recommendations(context, context.role, skills),
        _template_outlook_reason(context.metrics),
    )
