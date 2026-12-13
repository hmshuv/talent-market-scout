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
    Counted,
    DemandMetrics,
    Direction,
    MetricConfidence,
    OutlookLabel,
    OutlookLean,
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
LEAN_MIDPOINT = (FAVOURABLE_BELOW + HARD_TO_FILL_FROM) / 2
"""At Low confidence the label is held at Competitive; the score's side of the band's middle
(0.50) says which way it leans."""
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


def skills_confidence(skills: SkillMetrics, skill: Counted | None = None) -> MetricConfidence:
    """Sample = postings that list any skill, the base of every skill share. The level is
    capped by the top skill's own count (a share resting on under 10 postings is Low), and
    High also needs a top skill in >= 30% of the postings that list skills. Given ``skill``,
    the same rule rates that one skill's share and names it in the reason."""
    n = skills.with_skills_count
    top = skill or (skills.top_skills[0] if skills.top_skills else None)
    top_count = top.count if top is not None else 0
    level = level_for(min(n, top_count))
    named = f"{top.label} in" if skill is not None and top is not None else "top skill in"
    reason = f"{n} postings list skills, {named} {top_count} of {n}"
    if level == "High" and top is not None and top.share < MIN_TOP_SKILL_SHARE:
        level, reason = "Medium", f"{reason} (no dominant skill)"
    if skills.basis == "full_text":
        reason = f"{reason}; from {skills.analysed_count} full-text postings"
    return MetricConfidence(level=level, reason=reason)


# ---------------------------------------------------------------------------
# Hiring outlook
# ---------------------------------------------------------------------------
EXPLANATIONS: dict[str, dict[Direction, str]] = {
    "market_size": {
        "harder": "{value}: a small set of comparable openings raises the difficulty estimate.",
        "neutral": "{value}: a mid-sized market, neither rare nor common.",
        "easier": "{value}: a large set of comparable openings lowers the difficulty estimate.",
    },
    "freshness": {
        "harder": "{value}: many new ads, so employers are competing for candidates right now.",
        "neutral": "{value}: a steady flow of new ads, neither a rush nor a lull.",
        "easier": "{value}: few new ads, so there is little fresh competition for candidates.",
    },
    "skill_specialisation": {
        "harder": "{value}: employers ask for varied, specialised profiles, a narrower pool.",
        "neutral": "{value}: a partly shared skill set with some specialised asks.",
        "easier": "{value}: most ask for the same core stack, so many candidates fit.",
    },
    "pay_spread": {
        "harder": "{value}: a tight band, so there is little room to outbid on salary.",
        "neutral": "{value}: a moderate band, with some room to outbid on salary.",
        "easier": "{value}: a wide band, so a stronger offer can stand out.",
    },
    "employer_spread": {
        "harder": "{value}: demand is spread over many firms, each competing with many rivals.",
        "neutral": "{value}: a mix of large and small hirers.",
        "easier": "{value}: a few firms dominate, so there are fewer rival employers.",
    },
}
"""One sentence per signal and direction, picked by code from the signal's difficulty.

Why: a single generic sentence per signal let the brief say "211 ads is neutral because fewer
ads means a rarer role". Picking the sentence from the value means the text and the number
always point the same way.
"""


def direction_of(difficulty: float) -> Direction:
    """The label cut-offs applied to one signal: which way it pushes the outlook."""
    if difficulty >= HARD_TO_FILL_FROM:
        return "harder"
    return "easier" if difficulty < FAVOURABLE_BELOW else "neutral"


def _signal(name: str, value: float | None, difficulty: float | None, shown: str) -> OutlookSignal:
    """A scored signal explains itself by direction; an unscored one says why (``shown``)."""
    direction = None if difficulty is None else direction_of(difficulty)
    why = shown if direction is None else EXPLANATIONS[name][direction].format(value=shown)
    return OutlookSignal(
        name=name,
        value=value,
        difficulty=difficulty,
        weight=WEIGHTS[name],
        direction=direction,
        explanation=why,
    )


def _clamp(value: float) -> float:
    return min(1.0, max(0.0, value))


def _market_size(demand: DemandMetrics) -> OutlookSignal:
    volume = demand.market_size
    if volume is None:
        return _signal(
            "market_size",
            None,
            None,
            "Market size unknown. No API total. Remaining signals are reweighted.",
        )
    span = math.log10(COMMON_ADS / NICHE_ADS)
    difficulty = 1 - _clamp(math.log10(max(volume, 1) / NICHE_ADS) / span)
    source = "ads listed on Adzuna"
    scored = difficulty if demand.relevant_count else None
    shown = f"{volume} {source}" if scored is not None else "Not scored: no relevant postings."
    return _signal("market_size", float(volume), scored, shown)


def _freshness(demand: DemandMetrics) -> OutlookSignal:
    window = next((c for c in demand.posted_within if c.label == FRESH_WINDOW), None)
    enough = window is not None and demand.dated_count >= MIN_SIGNAL_POSTINGS
    value = window.share if window is not None and enough else None
    if value is None:
        shown = f"Not scored: {demand.dated_count} dated postings (needs {MIN_SIGNAL_POSTINGS})."
    else:
        shown = f"{value:.0%} of postings went up in the {FRESH_WINDOW}"
    return _signal("freshness", value, value, shown)


def _employer_spread(demand: DemandMetrics) -> OutlookSignal:
    enough = demand.relevant_count >= MIN_SIGNAL_POSTINGS
    value = demand.top5_employer_share if enough else None
    if value is None:
        shown = f"Not scored: {demand.relevant_count} postings (needs {MIN_SIGNAL_POSTINGS})."
    else:
        shown = f"the top 5 employers hold {value:.0%} of postings"
    return _signal("employer_spread", value, None if value is None else 1 - value, shown)


def _pay_spread(pay: PayMetrics) -> OutlookSignal:
    """A tight band means employers pay the going rate, so an offer cannot win cheaply."""
    spread = pay.iqr_to_median if pay.sample_size >= MIN_SIGNAL_POSTINGS else None
    if spread is None:
        shown = f"Not scored: {pay.sample_size} stated salaries (needs {MIN_SIGNAL_POSTINGS})."
        return _signal("pay_spread", None, None, shown)
    difficulty = 1 - _clamp(spread / MAX_PAY_SPREAD)
    shown = f"the typical pay range is {spread:.0%} as wide as the median salary"
    return _signal("pay_spread", spread, difficulty, shown)


def _skill_specialisation(skills: SkillMetrics) -> OutlookSignal:
    """Coverage of the top 3 skills among postings that list skills: low coverage means
    employers ask for varied, specialised profiles rather than one common stack."""
    if skills.with_skills_count < MIN_SKILL_POSTINGS:
        why = f"Not scored: {skills.with_skills_count} postings list skills (needs 30)."
        return _signal("skill_specialisation", None, None, why)
    covered = set().union(*(set(item.evidence_ids) for item in skills.top_skills[:3]))
    coverage = len(covered) / skills.with_skills_count
    shown = f"{coverage:.0%} of skill-listing postings ask for a top-3 skill"
    return _signal("skill_specialisation", coverage, 1 - coverage, shown)


def label_for(score: float) -> OutlookLabel:
    if score < FAVOURABLE_BELOW:
        return "Favourable"
    return "Competitive" if score < HARD_TO_FILL_FROM else "Hard to fill"


def confident_label(score: float, level: Confidence) -> tuple[OutlookLabel, OutlookLean | None]:
    """The label and, at Low confidence, the lean. Favourable and Hard to fill are strong
    claims a client acts on; one or two scored signals cannot carry them, so a Low outlook
    stays Competitive and says which way the evidence points."""
    label = label_for(score)
    if level != "Low":
        return label, None
    return "Competitive", "favourable" if score < LEAN_MIDPOINT else "hard to fill"


def describe_label(label: OutlookLabel | None, lean: OutlookLean | None) -> str:
    """'Competitive, leaning hard to fill': the label as every surface prints it."""
    if label is None:
        return "Not scored"
    return f"{label}, leaning {lean}" if lean else label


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
    label, lean = (None, None) if score is None else confident_label(score, confidence.level)
    return OutlookMetrics(
        score=score,
        label=label,
        lean=lean,
        confidence=confidence,
        signals=signals,
        cutoffs=CUTOFFS,
    )
