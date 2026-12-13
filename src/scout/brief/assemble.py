"""Assembling the MarketBrief in code, from the model's draft or from templates.

Why: design rules 2 and 3. The model contributes sentences only; every insight's confidence,
posting count and evidence ids come from the facts its metric_keys name, the salary band and
lead skills carry the confidence computed for them, ad tips keep the evidence their rule
found, and run notes come from state. The template path builds the same brief from the same
facts when both models fail, so a run always ends with a brief.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime

from scout.brief.ad_tips import LEVEL_TIP, display_title, titled
from scout.brief.facts import Fact
from scout.brief.money import format_money, percent
from scout.brief.recruiter import complete
from scout.brief.validate import DraftRules, canonical
from scout.knowledge import entries
from scout.schemas import (
    BriefDraft,
    Confidence,
    CoverageKey,
    HiringOutlook,
    Insight,
    MarketBrief,
    MarketMetrics,
    OutlookSignal,
    Recommendations,
    RunNotes,
    SalaryBand,
    Seniority,
)

TEMPLATE_GROUPS = (
    "volume",
    "freshness",
    "employers",
    "seniority",
    "pay_level",
    "pay_disclosure",
    "skills",
    "conversion",
)
"""The template brief's insights, one per metric group, in brief order: demand, pay, skills,
then PPO mentions (intern searches only).
Work mode is left to its ad tip. A group with required facts is worded by their sentences
(brief.required), so the template meets the same coverage rule as a written draft."""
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
    seniority: Seniority = "any"
    """The level the client asked for; the title and the level tip both follow it."""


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
        period=pay.period,
        p25=pay.p25,
        median=pay.median,
        p75=pay.p75,
        sample_size=pay.sample_size,
        disclosure_rate=pay.disclosure_rate,
        confidence=confidence.level,
        confidence_reason=confidence.reason,
    )


def _title(context: BriefContext, title: str) -> tuple[str, str]:
    """The title to advertise and a note, agreeing with the level tip.

    With a requested level the title carries it ('Senior Data Analyst'), as the tip's example
    does. Without one, when the tip fired, the title stays bare and the note asks for the
    level, rather than the title quietly contradicting the tip.
    """
    title = display_title(title, context.role)
    if context.seniority != "any":
        return titled(title, context.seniority), ""
    if LEVEL_TIP in context.rules.tips:
        return title, "add the level you are hiring for (see the job ad tips)"
    return title, ""


def _recommendations(context: BriefContext, title: str, skills: list[str]) -> Recommendations:
    confidence = context.metrics.confidence["skills"]
    shown, note = _title(context, title)
    return Recommendations(
        suggested_title=shown,
        title_note=note,
        salary_band=salary_band(context.metrics),
        lead_skills=skills,
        skill_categories={
            name: entries("skills")[name]["category"]
            for name in skills
            if name in entries("skills")
        },
        lead_skills_confidence=confidence.level if skills else None,
        lead_skills_reason=confidence.reason if skills else "",
        ad_tips=list(context.rules.tips.values()),
    )


def hiring_outlook(metrics: MarketMetrics, reason: str) -> HiringOutlook:
    outlook = metrics.outlook
    return HiringOutlook(
        label=outlook.label,
        lean=outlook.lean,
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
    # Comparisons must keep both denominators and the date, even after a model fallback.
    for key, trend in context.rules.facts.items():
        if key.startswith("trend."):
            insights.append(insight_from([trend], trend.text))
    if context.metrics.demand.market_size is None:
        outlook_reason += (
            " Market size is unknown without an API total. Only available signals count."
        )
    summary = scope_summary(summary, context.role, context.location, context.metrics)
    brief = MarketBrief(
        role=context.role,
        location=context.location,
        generated_at=context.generated_at,
        summary=summary,
        insights=insights,
        recommendations=recommendations,
        hiring_outlook=hiring_outlook(context.metrics, outlook_reason),
        run_notes=context.run_notes,
    )
    return complete(brief, context.metrics)


def _cited(keys: list[str], rules: DraftRules) -> list[str]:
    """The draft's keys, plus every key of a list it names (employers, skills).

    A statement naming five employers must carry all five evidence sets, but a draft may
    cite at most four keys, so code completes the list rather than trusting the model to.
    """
    extra = [
        key
        for requirement in rules.required
        if requirement.names and set(keys) & set(requirement.keys)
        for key in requirement.keys
    ]
    return list(dict.fromkeys([*keys, *extra]))


def assemble(draft: BriefDraft, context: BriefContext) -> MarketBrief:
    """The brief from a draft that passed draft_problems."""
    rules = context.rules
    insights = [
        insight_from([rules.facts[key] for key in _cited(i.metric_keys, rules)], i.statement)
        for i in draft.insights
        if not any(key.startswith("trend.") for key in i.metric_keys)
    ]
    skills = [canonical(skill, rules.lead_skills) for skill in draft.lead_skills]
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


def _template_insights(rules: DraftRules) -> list[Insight]:
    facts, insights = rules.facts, []
    for group in TEMPLATE_GROUPS:
        in_group = [fact for fact in facts.values() if fact.group == group]
        required = [r for r in rules.required if any(fact.key in r.keys for fact in in_group)]
        if required:
            cited = [fact for fact in in_group if any(fact.key in r.keys for r in required)]
            insights.append(insight_from(cited, " ".join(r.statement for r in required)))
        elif in_group:
            insights.append(insight_from(in_group[:1], _sentence(in_group[0].text)))
    return insights


def scope_summary(summary: str, role: str, location: str, metrics: MarketMetrics) -> str:
    """Never let a wider attempted query become the population in the lead sentence.

    A lead that misses the location is replaced by code's own size-and-pace sentence, which
    names it; prefixing 'Bangalore — ' instead read as a duplicate once the model's sentence
    named the place in other words ('For Data Analyst in Bangalore, ...').
    """
    if location not in summary or (
        re.search(r"(?i)\b(all of|across|throughout) (india|uk|us)\b|country-wide", summary)
        and "country-wide" not in location
    ):
        rest = re.split(r"(?<=[.!?])\s+", summary.strip(), maxsplit=1)[1:]
        return " ".join([size_and_pace(role, location, metrics), *rest])
    return summary


def size_and_pace(role: str, location: str, metrics: MarketMetrics) -> str:
    demand = metrics.demand
    fresh = next((c for c in demand.posted_within if c.label == "last 14 days"), None)
    size = (
        f"{demand.market_size} {role} ads are listed on Adzuna in {location}"
        if demand.market_size is not None
        else f"{demand.relevant_count} {role} postings in {location} were found"
    )
    if fresh is None or not demand.dated_count:
        return f"{size}."
    return (
        f"{size}, and {fresh.count} of the {demand.dated_count} analysed "
        f"({percent(fresh.share)}) went up in the last 14 days."
    )


def _caveat(metrics: MarketMetrics, metric: CoverageKey) -> str:
    """The plain-words caveat of a thin metric ('; based on only 7 salaries, so treat it as a
    rough guide')."""
    coverage = metrics.coverage.get(metric)
    return f"; {coverage.caveat}" if coverage is not None and coverage.caveat else ""


def _key_finding(context: BriefContext) -> str:
    """The pay or skills finding in plain words: its base and any caveat, never a confidence
    label (the brief prints confidence beside each figure, not inside the summary)."""
    metrics = context.metrics
    band = salary_band(metrics)
    if band is not None:
        median = format_money(band.median, band.currency, band.period)
        base = f"from {band.sample_size} stated salaries{_caveat(metrics, 'pay')}"
        return f"Median stated pay is {median}, {base}."
    skills = [f for key, f in context.rules.facts.items() if key.startswith("skills.top[")]
    if skills:
        top = skills[0].text.replace(": in ", " is asked for in ", 1)
        return f"{top}{_caveat(metrics, 'skills')}."
    return f"Only {_sentence(context.rules.facts['salary.disclosure'].text)}"


def _template_summary(context: BriefContext) -> str:
    """Market size and pace; the main pay or skills finding with its caveat; the next step."""
    sentences = [size_and_pace(context.role, context.location, context.metrics)]
    if context.metrics.demand.relevant_count:
        sentences.append(_key_finding(context))
    tips = list(context.rules.tips.values())
    if tips:
        sentences.append(f"Next step: {tips[0].text[:1].lower()}{tips[0].text[1:]}")
    else:
        sentences.append("Use the evidence below to set the ad's title, pay and requirements.")
    return " ".join(sentences)


def _template_outlook_reason(metrics: MarketMetrics) -> str:
    """The signal that most supports the label: the hardest one unless the label is
    Favourable, then the easiest, so the reason never argues against its own label."""
    scored = [s for s in metrics.outlook.signals if s.difficulty is not None]
    if not scored:
        return "No outlook signal had enough data to score."
    easy = metrics.outlook.label == "Favourable" or metrics.outlook.lean == "favourable"

    def support(signal: OutlookSignal) -> float:
        difficulty = signal.difficulty or 0.0
        return float(signal.weight) * (1 - difficulty if easy else difficulty)

    top = max(scored, key=support)
    explanation = top.explanation[:1].upper() + top.explanation[1:]
    return f"Strongest signal, {top.name.replace('_', ' ')}: {explanation}"


def template_brief(context: BriefContext) -> MarketBrief:
    """A plain brief from the facts alone, for when no model produced a usable draft."""
    skills = list(context.rules.lead_skills)
    return _brief(
        context,
        _template_summary(context),
        _template_insights(context.rules),
        _recommendations(context, context.role, skills),
        _template_outlook_reason(context.metrics),
    )
