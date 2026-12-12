"""Confidence per metric and the hiring-outlook score, both computed by code.

Why: design rule 3. The LLM may explain a label but never chooses it. Confidence comes from
sample size plus one consistency check per metric; the outlook is a weighted mean of five
documented signals, each stored with its value so the brief can say what drove the label.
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
    "demand_volume": 0.30,
    "skill_specialisation": 0.25,
    "employer_competition": 0.20,
    "freshness": 0.15,
    "pay_disclosure": 0.10,
}
"""Volume and specialisation decide most of how hard a hire is; the others refine it. Pay
disclosure is weakest because it measures transparency, not pay level."""
FAVOURABLE_BELOW = 0.40
HARD_TO_FILL_FROM = 0.60
"""Score cut-offs: a middle band of 0.2 keeps 'Competitive' for genuinely mixed signals."""
CUTOFFS = (
    f"Favourable below {FAVOURABLE_BELOW}, Competitive from {FAVOURABLE_BELOW} to "
    f"{HARD_TO_FILL_FROM}, Hard to fill from {HARD_TO_FILL_FROM} (0 easy, 1 hard)."
)
FRESH_WINDOW = "last 14 days"
VOLUME_SATURATION = 1_000
"""Demand difficulty grows with log10 of open ads and saturates at 1,000 (score 1.0)."""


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
    """Sample = postings naming any skill; High also needs a top skill in >= 30% of postings."""
    n = skills.with_skills_count
    top_share = skills.top_skills[0].share if skills.top_skills else 0.0
    level = level_for(n)
    reason = f"{n} postings name skills, top skill in {top_share:.0%}"
    if level == "High" and top_share < MIN_TOP_SKILL_SHARE:
        level, reason = "Medium", f"{reason} (no dominant skill)"
    return MetricConfidence(level=level, reason=reason)


# ---------------------------------------------------------------------------
# Hiring outlook
# ---------------------------------------------------------------------------
def _signal(name: str, value: float | None, difficulty: float | None, why: str) -> OutlookSignal:
    return OutlookSignal(
        name=name, value=value, difficulty=difficulty, weight=WEIGHTS[name], explanation=why
    )


def _demand_volume(demand: DemandMetrics) -> OutlookSignal:
    volume = demand.market_size if demand.market_size is not None else demand.relevant_count
    difficulty = min(1.0, math.log10(max(volume, 1)) / math.log10(VOLUME_SATURATION))
    source = "Adzuna's count of open ads" if demand.market_size is not None else "postings sampled"
    why = f"{volume} {source}; more open roles means more employers chasing the same people."
    return _signal(
        "demand_volume", float(volume), difficulty if demand.relevant_count else None, why
    )


def _freshness(demand: DemandMetrics) -> OutlookSignal:
    window = next((c for c in demand.posted_within if c.label == FRESH_WINDOW), None)
    value = window.share if window and demand.dated_count else None
    why = f"Share posted in the {FRESH_WINDOW}; a burst of new ads means hiring is active now."
    return _signal("freshness", value, value, why)


def _employer_competition(demand: DemandMetrics) -> OutlookSignal:
    value = demand.top5_employer_share if demand.relevant_count else None
    why = "Share held by the top 5 employers; demand spread over many firms is harder to win."
    return _signal("employer_competition", value, None if value is None else 1 - value, why)


def _pay_disclosure(pay: PayMetrics, relevant: int) -> OutlookSignal:
    value = pay.disclosure_rate if relevant else None
    why = "Share of postings disclosing pay; open pay means competing offers are visible."
    return _signal("pay_disclosure", value, value, why)


def _skill_specialisation(skills: SkillMetrics) -> OutlookSignal:
    """Coverage of the top 3 skills among postings that name skills: low coverage means
    employers ask for varied, specialised profiles rather than one common stack."""
    if not skills.with_skills_count:
        return _signal("skill_specialisation", None, None, "No postings named skills.")
    covered = set().union(*(set(item.evidence_ids) for item in skills.top_skills[:3]))
    coverage = len(covered) / skills.with_skills_count
    why = "Share of skill-naming postings asking for a top-3 skill; low means specialised asks."
    return _signal("skill_specialisation", coverage, 1 - coverage, why)


def label_for(score: float) -> OutlookLabel:
    if score < FAVOURABLE_BELOW:
        return "Favourable"
    return "Competitive" if score < HARD_TO_FILL_FROM else "Hard to fill"


def hiring_outlook(demand: DemandMetrics, pay: PayMetrics, skills: SkillMetrics) -> OutlookMetrics:
    """Weighted mean difficulty over the signals that have data (weights renormalised)."""
    signals = [
        _demand_volume(demand),
        _skill_specialisation(skills),
        _employer_competition(demand),
        _freshness(demand),
        _pay_disclosure(pay, demand.relevant_count),
    ]
    scored = [s for s in signals if s.difficulty is not None]
    total = sum(s.weight for s in scored)
    if not total:
        return OutlookMetrics(score=None, label=None, signals=signals, cutoffs=CUTOFFS)
    score = sum(s.weight * (s.difficulty or 0.0) for s in scored) / total
    return OutlookMetrics(score=score, label=label_for(score), signals=signals, cutoffs=CUTOFFS)
