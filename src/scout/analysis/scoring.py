"""Confidence per metric and the hiring-outlook score, both computed by code.

Why: design rule 3. The LLM may explain a label but never chooses it. Confidence comes from
sample size plus one consistency check per metric; the outlook is a weighted mean of five
documented signals, each stored with its value so the brief can say what drove the label.
A signal without enough data is left out, not guessed, and the outlook's own confidence says
how many signals it rests on.
"""

from __future__ import annotations

import math

from scout.schemas import (
    Confidence,
    DemandMetrics,
    MetricConfidence,
    OutlookLabel,
    OutlookMetrics,
    OutlookSignal,
    PayMetrics,
    SkillMetrics,
)

HIGH_MIN_N = 30
"""At 30+ postings a median or a share moves little when one posting is added or removed."""
MEDIUM_MIN_N = 10
"""Below 10 a single posting shifts a share by 10 points or more: Low."""
MAX_PAY_SPREAD = 0.5
"""IQR/median above 0.5 means the middle half of salaries spans more than half the median:
the 'typical' pay is too spread to quote with High confidence."""
MIN_TOP_SKILL_SHARE = 0.30
"""If no skill appears in 30% of postings, there is no clear core stack to report as High."""

WEIGHTS = {
    "market_size": 0.30,
    "freshness": 0.35,
    "skill_specialisation": 0.20,
    "pay_spread": 0.10,
    "employer_spread": 0.05,
}
"""Calibrated on the four reference scenarios in tests/test_outlook_scenarios.py, not on any
one run: of the weightings (steps of 0.05) that label all four as expected, this one keeps
every scenario furthest from a cut-off (>= 0.09). Market size and freshness lead because a
rare role is hard to fill and an old niche ad is less contested than a fresh one. Employer
spread is weakest because a small sample mechanically has fewer employers."""
FAVOURABLE_BELOW = 0.40
HARD_TO_FILL_FROM = 0.60
"""Score cut-offs: a middle band of 0.2 keeps 'Competitive' for genuinely mixed signals."""
CUTOFFS = (
    f"Favourable below {FAVOURABLE_BELOW}, Competitive from {FAVOURABLE_BELOW} to "
    f"{HARD_TO_FILL_FROM}, Hard to fill from {HARD_TO_FILL_FROM} (0 easy, 1 hard)."
)
FRESH_WINDOW = "last 14 days"
NICHE_ADS = 20
COMMON_ADS = 2_000
"""Market size difficulty falls with log10 of open ads: 20 or fewer is a niche role (1.0),
2,000 or more a common one (0.0), and 200 sits in the middle (0.5). Few ads means few people
already doing the job, which is the closest proxy for supply that postings offer."""
MIN_SIGNAL_POSTINGS = MEDIUM_MIN_N
"""Freshness, employer spread and pay spread are scored only with 10+ data points; below
that one posting moves the value by 10 points or more."""
MIN_SKILL_POSTINGS = HIGH_MIN_N
"""Top-3 skill coverage swings by a third when one of a dozen postings changes, so the
specialisation signal needs 30+ postings that list skills."""
HIGH_OUTLOOK_SIGNALS = 4
MEDIUM_OUTLOOK_SIGNALS = 3
"""Outlook confidence: 4-5 of the 5 signals scored is High, 3 Medium, fewer Low."""


def level_for(n: int) -> Confidence:
    if n >= HIGH_MIN_N:
        return "High"
    return "Medium" if n >= MEDIUM_MIN_N else "Low"


def demand_confidence(demand: DemandMetrics) -> MetricConfidence:
    n = demand.relevant_count
    return MetricConfidence(level=level_for(n), reason=f"{n} relevant postings")


def pay_confidence(pay: PayMetrics) -> MetricConfidence:
    """High also needs a tight spread (IQR/median <= MAX_PAY_SPREAD)."""
    n = pay.sample_size
    level = level_for(n)
    spread = pay.iqr_to_median
    reason = f"{n} salaries" + (f", IQR/median {spread:.2f}" if spread is not None else "")
    if level == "High" and (spread is None or spread > MAX_PAY_SPREAD):
        level, reason = "Medium", f"{reason} (wide spread)"
    return MetricConfidence(level=level, reason=reason)


def skills_confidence(skills: SkillMetrics) -> MetricConfidence:
    """Sample = postings that list any skill, the base of every skill share. The level is
    capped by the top skill's own count (a share resting on under 10 postings is Low), and
    High also needs a top skill in >= 30% of the postings that list skills."""
    n = skills.with_skills_count
    top = skills.top_skills[0] if skills.top_skills else None
    top_count = top.count if top is not None else 0
    level = level_for(min(n, top_count))
    reason = f"{n} postings list skills, top skill in {top_count} of {n}"
    if level == "High" and top is not None and top.share < MIN_TOP_SKILL_SHARE:
        level, reason = "Medium", f"{reason} (no dominant skill)"
    return MetricConfidence(level=level, reason=reason)


# ---------------------------------------------------------------------------
# Hiring outlook
# ---------------------------------------------------------------------------
def _signal(name: str, value: float | None, difficulty: float | None, why: str) -> OutlookSignal:
    return OutlookSignal(
        name=name, value=value, difficulty=difficulty, weight=WEIGHTS[name], explanation=why
    )


def _clamp(value: float) -> float:
    return min(1.0, max(0.0, value))


def _market_size(demand: DemandMetrics) -> OutlookSignal:
    volume = demand.market_size if demand.market_size is not None else demand.relevant_count
    span = math.log10(COMMON_ADS / NICHE_ADS)
    difficulty = 1 - _clamp(math.log10(max(volume, 1) / NICHE_ADS) / span)
    source = "ads listed on Adzuna" if demand.market_size is not None else "relevant postings"
    why = f"{volume} {source}; fewer ads means a rarer role and fewer people already doing it."
    return _signal("market_size", float(volume), difficulty if demand.relevant_count else None, why)


def _freshness(demand: DemandMetrics) -> OutlookSignal:
    window = next((c for c in demand.posted_within if c.label == FRESH_WINDOW), None)
    enough = window is not None and demand.dated_count >= MIN_SIGNAL_POSTINGS
    value = window.share if window is not None and enough else None
    why = f"Share posted in the {FRESH_WINDOW}; many new ads means employers compete right now."
    return _signal("freshness", value, value, why)


def _employer_spread(demand: DemandMetrics) -> OutlookSignal:
    enough = demand.relevant_count >= MIN_SIGNAL_POSTINGS
    value = demand.top5_employer_share if enough else None
    why = "Share held by the top 5 employers; demand spread over many firms is harder to win."
    return _signal("employer_spread", value, None if value is None else 1 - value, why)


def _pay_spread(pay: PayMetrics) -> OutlookSignal:
    """A tight band means employers pay the going rate, so an offer cannot win cheaply."""
    spread = pay.iqr_to_median if pay.sample_size >= MIN_SIGNAL_POSTINGS else None
    difficulty = None if spread is None else 1 - _clamp(spread / MAX_PAY_SPREAD)
    why = "Pay spread (IQR/median); a tight band leaves little room to outbid on salary."
    return _signal("pay_spread", spread, difficulty, why)


def _skill_specialisation(skills: SkillMetrics) -> OutlookSignal:
    """Coverage of the top 3 skills among postings that list skills: low coverage means
    employers ask for varied, specialised profiles rather than one common stack."""
    if skills.with_skills_count < MIN_SKILL_POSTINGS:
        why = f"Not scored: {skills.with_skills_count} postings list skills (needs 30)."
        return _signal("skill_specialisation", None, None, why)
    covered = set().union(*(set(item.evidence_ids) for item in skills.top_skills[:3]))
    coverage = len(covered) / skills.with_skills_count
    why = "Share of skill-listing postings asking for a top-3 skill; low means specialised asks."
    return _signal("skill_specialisation", coverage, 1 - coverage, why)


def label_for(score: float) -> OutlookLabel:
    if score < FAVOURABLE_BELOW:
        return "Favourable"
    return "Competitive" if score < HARD_TO_FILL_FROM else "Hard to fill"


def outlook_confidence(scored: int, total: int) -> MetricConfidence:
    """More scored signals means the label rests on more independent evidence."""
    if scored >= HIGH_OUTLOOK_SIGNALS:
        level: Confidence = "High"
    else:
        level = "Medium" if scored >= MEDIUM_OUTLOOK_SIGNALS else "Low"
    return MetricConfidence(level=level, reason=f"{scored} of {total} signals had enough data")


def hiring_outlook(demand: DemandMetrics, pay: PayMetrics, skills: SkillMetrics) -> OutlookMetrics:
    """Weighted mean difficulty over the signals that have data (weights renormalised)."""
    signals = [
        _market_size(demand),
        _freshness(demand),
        _skill_specialisation(skills),
        _pay_spread(pay),
        _employer_spread(demand),
    ]
    scored = [s for s in signals if s.difficulty is not None]
    confidence = outlook_confidence(len(scored), len(signals))
    total = sum(s.weight for s in scored)
    score = sum(s.weight * (s.difficulty or 0.0) for s in scored) / total if total else None
    return OutlookMetrics(
        score=score,
        label=None if score is None else label_for(score),
        confidence=confidence,
        signals=signals,
        cutoffs=CUTOFFS,
    )
