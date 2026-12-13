"""Outlook signals explain themselves by direction: the sentence always agrees with the value.

Why: one generic sentence per signal let a real brief say "211 ads is neutral because fewer ads
means a rarer role". Each signal is pushed to all three directions here through the same
hiring_outlook call a run makes, and must pick the sentence for that direction.
"""

from __future__ import annotations

import pytest

from scout.analysis.scoring import (
    EXPLANATIONS,
    confident_label,
    describe_label,
    direction_of,
    hiring_outlook,
)
from scout.schemas import (
    Confidence,
    Counted,
    DemandMetrics,
    Direction,
    OutlookSignal,
    PayMetrics,
    SkillMetrics,
)


def _ids(n: int, prefix: str = "p") -> list[str]:
    return [f"{prefix}{i}" for i in range(n)]


def _counted(label: str, ids: list[str], base: int) -> Counted:
    return Counted(label=label, count=len(ids), share=len(ids) / base, evidence_ids=ids)


def _signal(
    name: str,
    *,
    ads: int = 200,
    fresh: float = 0.5,
    top5: float = 0.5,
    spread: float = 0.25,
    coverage: int = 15,
) -> OutlookSignal:
    """One signal from a market where every other signal sits at neutral."""
    demand = DemandMetrics.model_construct(
        market_size=ads,
        relevant_count=50,
        dated_count=50,
        posted_within=[_counted("last 14 days", _ids(round(fresh * 50)), 50)],
        top5_employer_share=top5,
    )
    pay = PayMetrics.model_construct(sample_size=20, iqr_to_median=spread)
    covered = _ids(coverage)
    skills = SkillMetrics.model_construct(
        with_skills_count=30, top_skills=[_counted("SQL", covered, 30)]
    )
    outlook = hiring_outlook(demand, pay, skills)
    return next(s for s in outlook.signals if s.name == name)


SPREAD = "the typical pay range is {} as wide as the median salary"
CASES: list[tuple[str, dict[str, float], Direction, str]] = [
    ("market_size", {"ads": 20}, "harder", "20 ads listed on Adzuna"),
    ("market_size", {"ads": 200}, "neutral", "200 ads listed on Adzuna"),
    ("market_size", {"ads": 3_000}, "easier", "3000 ads listed on Adzuna"),
    ("freshness", {"fresh": 0.8}, "harder", "80% of postings went up in the last 14 days"),
    ("freshness", {"fresh": 0.5}, "neutral", "50% of postings went up in the last 14 days"),
    ("freshness", {"fresh": 0.2}, "easier", "20% of postings went up in the last 14 days"),
    ("employer_spread", {"top5": 0.2}, "harder", "the top 5 employers hold 20% of postings"),
    ("employer_spread", {"top5": 0.5}, "neutral", "the top 5 employers hold 50% of postings"),
    ("employer_spread", {"top5": 0.8}, "easier", "the top 5 employers hold 80% of postings"),
    ("pay_spread", {"spread": 0.1}, "harder", SPREAD.format("10%")),
    ("pay_spread", {"spread": 0.25}, "neutral", SPREAD.format("25%")),
    ("pay_spread", {"spread": 0.45}, "easier", SPREAD.format("45%")),
    ("skill_specialisation", {"coverage": 6}, "harder",
     "20% of skill-listing postings ask for a top-3 skill"),
    ("skill_specialisation", {"coverage": 15}, "neutral",
     "50% of skill-listing postings ask for a top-3 skill"),
    ("skill_specialisation", {"coverage": 27}, "easier",
     "90% of skill-listing postings ask for a top-3 skill"),
]  # fmt: skip


@pytest.mark.parametrize(("name", "market", "direction", "value"), CASES)
def test_each_signal_explains_the_direction_its_value_pushes(
    name: str, market: dict[str, float], direction: Direction, value: str
) -> None:
    signal = _signal(name, **market)  # type: ignore[arg-type]
    assert signal.direction == direction
    assert signal.explanation == EXPLANATIONS[name][direction].format(value=value)


def test_every_signal_has_a_distinct_sentence_per_direction() -> None:
    for name, by_direction in EXPLANATIONS.items():
        assert set(by_direction) == {"harder", "neutral", "easier"}, name
        assert len(set(by_direction.values())) == 3, name


@pytest.mark.parametrize(
    ("difficulty", "direction"),
    [(0.0, "easier"), (0.399, "easier"), (0.40, "neutral"), (0.599, "neutral"), (0.60, "harder")],
)
def test_direction_uses_the_label_cut_offs(difficulty: float, direction: Direction) -> None:
    assert direction_of(difficulty) == direction


def test_an_unscored_signal_says_why_and_has_no_direction() -> None:
    pay = PayMetrics.model_construct(sample_size=7, iqr_to_median=0.31)
    demand = DemandMetrics.model_construct(
        market_size=None, relevant_count=0, dated_count=0, posted_within=[], top5_employer_share=0
    )
    skills = SkillMetrics.model_construct(with_skills_count=11, top_skills=[])
    signals = {s.name: s for s in hiring_outlook(demand, pay, skills).signals}
    assert signals["pay_spread"].direction is None
    assert signals["pay_spread"].explanation == "Not scored: 7 stated salaries (needs 10)."
    assert "unknown" in signals["market_size"].explanation
    assert signals["freshness"].explanation == "Not scored: 0 dated postings (needs 10)."


@pytest.mark.parametrize(
    ("score", "level", "label", "lean"),
    [
        (0.31, "Low", "Competitive", "favourable"),
        (0.70, "Low", "Competitive", "hard to fill"),
        (0.45, "Low", "Competitive", "favourable"),
        (0.55, "Low", "Competitive", "hard to fill"),
        (0.31, "Medium", "Favourable", None),
        (0.70, "High", "Hard to fill", None),
        (0.50, "Medium", "Competitive", None),
    ],
)
def test_strong_labels_need_at_least_medium_confidence(
    score: float, level: Confidence, label: str, lean: str | None
) -> None:
    """One or two scored signals cannot carry 'Favourable' or 'Hard to fill': the label holds
    at Competitive and says which way the score leans (its side of 0.50)."""
    assert confident_label(score, level) == (label, lean)


def test_the_lean_is_printed_with_the_label() -> None:
    assert describe_label("Competitive", "hard to fill") == "Competitive, leaning hard to fill"
    assert describe_label("Favourable", None) == "Favourable"
    assert describe_label(None, None) == "Not scored"
