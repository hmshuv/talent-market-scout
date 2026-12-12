"""Reference scenarios that calibrate the hiring outlook.

Why: the weights, curves and cut-offs in scoring.py are tuned so that these four synthetic
markets get the label a recruiter would expect, not so that one real run looks right. Each
scenario is built as postings and extractions and goes through the same metric functions as
a real run, so a change to any curve, weight or guard is checked end to end.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import pytest

from scout.analysis.demand import demand_metrics
from scout.analysis.salary import pay_metrics
from scout.analysis.scoring import hiring_outlook
from scout.analysis.skill_stats import skill_metrics
from scout.schemas import OutlookLabel, OutlookMetrics, Posting, PostingExtraction

NOW = datetime(2026, 12, 1, tzinfo=UTC)
COMMON_STACK = ["SQL", "Excel", "Power BI"]


@dataclass(frozen=True)
class Scenario:
    """A synthetic market, described the way a recruiter would describe it."""

    name: str
    postings: int
    market_size: int
    fresh_share: float  # share posted in the last 14 days
    stale_days: int  # age of the oldest non-fresh posting
    employers: int
    salaries: int
    pay_spread: float  # approximate IQR/median of the salaries
    with_skills: int
    common_stack: bool  # True: one shared stack; False: every posting asks for its own tools
    expected: tuple[OutlookLabel, ...]


SCENARIOS = [
    Scenario(
        name="common role, large market, many employers, fresh postings",
        postings=50,
        market_size=3_000,
        fresh_share=0.70,
        stale_days=29,
        employers=45,
        salaries=25,
        pay_spread=0.40,
        with_skills=40,
        common_stack=True,
        expected=("Favourable", "Competitive"),
    ),
    Scenario(
        name="common role, tight pay, high freshness",
        postings=50,
        market_size=800,
        fresh_share=0.90,
        stale_days=29,
        employers=40,
        salaries=30,
        pay_spread=0.10,
        with_skills=35,
        common_stack=True,
        expected=("Competitive",),
    ),
    Scenario(
        name="niche role, under 15 postings, specialised skills",
        postings=12,
        market_size=12,
        fresh_share=0.50,
        stale_days=29,
        employers=9,
        salaries=2,
        pay_spread=0.30,
        with_skills=12,
        common_stack=False,
        expected=("Hard to fill",),
    ),
    Scenario(
        name="niche role, old and stale postings",
        postings=12,
        market_size=14,
        fresh_share=1 / 12,  # ages count from the newest posting, so one is always "today"
        stale_days=80,
        employers=9,
        salaries=2,
        pay_spread=0.30,
        with_skills=12,
        common_stack=False,
        expected=("Competitive",),
    ),
]


def _age_days(index: int, scenario: Scenario) -> float:
    """Fresh postings spread over 0-13 days, the rest over 20..stale_days days."""
    fresh = round(scenario.postings * scenario.fresh_share)
    if index < fresh:
        return 13 * index / max(fresh - 1, 1)
    older = scenario.postings - fresh
    return 20 + (scenario.stale_days - 20) * (index - fresh) / max(older - 1, 1)


def _salary(index: int, scenario: Scenario) -> float | None:
    """Salaries spread evenly over median * (1 +- spread), so IQR/median ~= spread."""
    if index >= scenario.salaries:
        return None
    step = index / max(scenario.salaries - 1, 1)
    return 1_200_000 * (1 - scenario.pay_spread + 2 * scenario.pay_spread * step)


def _skills(index: int, scenario: Scenario) -> list[str]:
    if index >= scenario.with_skills:
        return []
    if scenario.common_stack:
        return [COMMON_STACK[index % 3], COMMON_STACK[(index + 1) % 3]]
    return [f"Niche tool {chr(65 + index)}", f"Niche method {chr(65 + index)}"]


def outlook_for(scenario: Scenario) -> OutlookMetrics:
    postings: dict[str, Posting] = {}
    extractions: dict[str, PostingExtraction] = {}
    for i in range(scenario.postings):
        pid = f"p{i}"
        salary = _salary(i, scenario)
        postings[pid] = Posting(
            id=pid,
            title="Analyst",
            company=f"Employer {i % scenario.employers}",
            created=NOW - timedelta(days=_age_days(i, scenario)),
            salary_min=salary,
            salary_max=salary,
        )
        extractions[pid] = PostingExtraction(
            posting_id=pid, is_relevant=True, skills=_skills(i, scenario)
        )
    demand = demand_metrics(postings, extractions, scenario.market_size, "test query")
    pay = pay_metrics(postings, extractions, "INR").metrics
    return hiring_outlook(demand, pay, skill_metrics(extractions))


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.name)
def test_reference_scenario_gets_expected_label(scenario: Scenario) -> None:
    outlook = outlook_for(scenario)
    assert outlook.label in scenario.expected, (outlook.score, outlook.signals)


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.name)
def test_reference_scenario_is_not_on_a_cutoff(scenario: Scenario) -> None:
    """A score within 0.03 of a cut-off would flip on one posting: calibration too fragile."""
    score = outlook_for(scenario).score
    assert score is not None
    assert min(abs(score - 0.40), abs(score - 0.60)) >= 0.03, score


def test_niche_scenarios_score_without_the_skills_signal() -> None:
    """12 postings list skills, under the 30 the specialisation signal needs: it is left out
    and the outlook says it rests on fewer signals."""
    outlook = outlook_for(SCENARIOS[2])
    skills = next(s for s in outlook.signals if s.name == "skill_specialisation")
    assert skills.difficulty is None
    assert outlook.confidence.level == "Medium"
    assert outlook.confidence.reason == "3 of 5 signals had enough data"


def test_common_market_scores_every_signal() -> None:
    outlook = outlook_for(SCENARIOS[0])
    assert all(s.difficulty is not None for s in outlook.signals)
    assert outlook.confidence.level == "High"
