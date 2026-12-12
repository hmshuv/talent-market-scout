"""Analysis maths: demand, pay, skills, confidence and outlook, checked against hand counts.

The fixture tests use the 50 real recorded Bangalore postings; the expected values in them
were worked out by hand from the fixture (see the comments next to each).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from scout.analysis.demand import demand_metrics
from scout.analysis.salary import pay_metrics, pay_sample, remove_outliers
from scout.analysis.scoring import (
    WEIGHTS,
    hiring_outlook,
    label_for,
    pay_confidence,
    skills_confidence,
)
from scout.analysis.skill_stats import cluster_keys, skill_metrics
from scout.schemas import PayMetrics, Posting, PostingExtraction
from scout.tools.adzuna import parse_postings

FIXTURE = Path(__file__).parents[1] / "fixtures" / "adzuna" / "aef7492f86fcec2d.json"
NOW = datetime(2026, 12, 12, tzinfo=UTC)


@pytest.fixture(scope="module")
def fixture_postings() -> dict[str, Posting]:
    record = json.loads(FIXTURE.read_text())
    postings, _ = parse_postings(record["response"]["results"], "data analyst")
    return {posting.id: posting for posting in postings}


def ex(posting_id: str, **fields: Any) -> PostingExtraction:
    return PostingExtraction(posting_id=posting_id, is_relevant=True, **fields)


def all_relevant(postings: dict[str, Posting]) -> dict[str, PostingExtraction]:
    return {pid: ex(pid) for pid in postings}


def posting(pid: str, days_old: float = 0, company: str | None = "Acme", **fields: Any) -> Posting:
    return Posting(id=pid, title="Data Analyst", company=company,
                   created=NOW - timedelta(days=days_old), **fields)  # fmt: skip


# ---------------------------------------------------------------------------
# The real fixture, checked by hand
# ---------------------------------------------------------------------------
def test_fixture_pay_matches_hand_calculation(fixture_postings: dict[str, Posting]) -> None:
    """Six real (non-predicted) salaries; midpoints in INR lakh: 16, 14.5, 11, 11, 6, 19.5.
    Sorted 6, 11, 11, 14.5, 16, 19.5 -> linear quartiles 11, 12.75, 15.625."""
    pay, warnings = pay_metrics(fixture_postings, all_relevant(fixture_postings), "INR")
    assert pay.sample_size == 6
    assert (pay.p25, pay.median, pay.p75) == pytest.approx((1_100_000, 1_275_000, 1_562_500))
    assert pay.iqr_to_median == pytest.approx(462_500 / 1_275_000)
    assert (pay.disclosed_count, pay.disclosure_rate) == (6, pytest.approx(0.12))
    assert pay.source_split == {"adzuna": 6}
    assert pay.predicted_excluded_ids == []
    assert pay.outlier_method == "sanity_bounds", "n = 6 < 8, so no IQR fences"
    assert "8000000035" in pay.evidence_ids
    assert warnings == []
    assert pay_confidence(pay).level == "Low"


def test_fixture_demand_matches_hand_counts(fixture_postings: dict[str, Posting]) -> None:
    """Hand count: 44 employers; Lumenics GSC IT DC has 3 postings; Marketsense, NovaHR,
    Orb and Pinery Detection 2 each, so the top 5 hold 11 of 50 postings."""
    demand = demand_metrics(fixture_postings, all_relevant(fixture_postings), market_size=211)
    assert demand.relevant_count == 50
    assert demand.unique_employers == 44
    assert [(e.label, e.count) for e in demand.top_employers] == [
        ("Lumenics GSC IT DC", 3), ("Marketsense", 2), ("NovaHR", 2), ("Orb", 2),
        ("Pinery Detection", 2),
    ]  # fmt: skip
    assert demand.top5_employer_share == pytest.approx(0.22)
    assert demand.as_of == datetime(2026, 12, 12, 12, 46, 18, tzinfo=UTC)
    assert demand.posted_within[-1].count == 50, "max_days_old=30 search"
    assert demand.seniority_mix[0].label == "any"


def test_demand_on_a_hand_checked_subset() -> None:
    postings = {
        "a": posting("a", 0, "Acme"),
        "b": posting("b", 3, "acme "),  # same employer, different spelling
        "c": posting("c", 10, "Beta"),
        "d": posting("d", 20, None),
    }
    extractions = {
        "a": ex("a", seniority="senior", work_mode="remote"),
        "b": ex("b", seniority="senior"),
        "c": ex("c", seniority="junior"),
        "d": ex("d"),
    }
    demand = demand_metrics(postings, extractions)
    assert [(w.label, w.count, w.share) for w in demand.posted_within] == [
        ("last 7 days", 2, 0.5), ("last 14 days", 3, 0.75), ("last 30 days", 4, 1.0),
    ]  # fmt: skip
    assert demand.median_age_days == pytest.approx(6.5)
    assert (demand.unique_employers, demand.unknown_employer_count) == (2, 1)
    assert demand.top_employers[0].evidence_ids == ["a", "b"]
    assert demand.top5_employer_share == pytest.approx(0.75)
    assert [(m.label, m.evidence_ids) for m in demand.seniority_mix] == [
        ("senior", ["a", "b"]), ("any", ["d"]), ("junior", ["c"]),
    ]  # fmt: skip
    assert demand.work_mode_mix[0].label == "any"


# ---------------------------------------------------------------------------
# Pay rules
# ---------------------------------------------------------------------------
def test_all_salaries_missing() -> None:
    postings = {pid: posting(pid) for pid in ("a", "b")}
    pay, warnings = pay_metrics(postings, {pid: ex(pid) for pid in postings}, "INR")
    assert (pay.sample_size, pay.median, pay.disclosure_rate) == (0, None, 0.0)
    assert pay.outlier_method is None
    assert warnings == []
    assert pay_confidence(pay).level == "Low"


def test_mixed_periods_are_annualised_and_other_currencies_excluded() -> None:
    postings = {pid: posting(pid) for pid in ("hourly", "annual", "monthly", "gbp", "adzuna")}
    postings["adzuna"] = posting("adzuna", salary_min=80_000, salary_max=100_000)
    stated = {
        "hourly": {"stated_salary_min": 45, "stated_salary_period": "hourly"},
        "annual": {"stated_salary_min": 90_000, "stated_salary_max": 110_000,
                   "stated_salary_period": "annual", "stated_salary_currency": "USD"},
        "monthly": {"stated_salary_min": 8_000, "stated_salary_period": "monthly"},
        "gbp": {"stated_salary_min": 50_000, "stated_salary_period": "annual",
                "stated_salary_currency": "GBP"},
    }  # fmt: skip
    extractions = {pid: ex(pid, **stated.get(pid, {})) for pid in postings}
    pay, warnings = pay_metrics(postings, extractions, "USD")
    # 45 x 2,080 = 93,600; 8,000 x 12 = 96,000; 100,000; Adzuna midpoint 90,000.
    assert sorted(pay.evidence_ids) == ["adzuna", "annual", "hourly", "monthly"]
    assert pay.median == pytest.approx((93_600 + 96_000) / 2)
    assert pay.source_split == {"stated": 3, "adzuna": 1}
    assert pay.currency_mismatch_ids == ["gbp"]
    assert pay.disclosed_count == 5, "the GBP posting disclosed pay, it is just not comparable"
    assert warnings == ["Excluded salaries not in USD from pay figures (postings gbp)."]


def test_predicted_salaries_are_never_used() -> None:
    postings = {
        "pred": posting("pred", salary_min=1_000_000, salary_max=1_200_000,
                        salary_is_predicted=True),
        "pred_but_stated": posting("pred_but_stated", salary_min=9_000_000,
                                   salary_is_predicted=True),
        "real": posting("real", salary_min=800_000, salary_max=800_000),
    }  # fmt: skip
    stated = ex("pred_but_stated", stated_salary_min=1_000_000, stated_salary_period="annual")
    extractions = {"pred": ex("pred"), "pred_but_stated": stated, "real": ex("real")}
    pay, _ = pay_metrics(postings, extractions, "INR")
    assert pay.predicted_excluded_ids == ["pred", "pred_but_stated"]
    assert sorted(pay.evidence_ids) == ["pred_but_stated", "real"]
    assert pay.source_split == {"stated": 1, "adzuna": 1}
    assert pay.median == pytest.approx(900_000)


def test_iqr_fences_remove_outliers_from_eight_salaries() -> None:
    values = [10, 11, 12, 12, 13, 14, 15, 90]  # lakh; Q1 11.75, Q3 14.25 -> fences 8, 18
    postings = {f"p{i}": posting(f"p{i}", salary_min=v * 100_000) for i, v in enumerate(values)}
    pay, warnings = pay_metrics(postings, {pid: ex(pid) for pid in postings}, "INR")
    assert (pay.outlier_method, pay.outlier_ids, pay.sample_size) == ("iqr", ["p7"], 7)
    assert warnings == ["Removed outlier salaries by 1.5 x IQR fences (postings p7)."]


def test_small_samples_use_sanity_bounds() -> None:
    postings = {"tiny": posting("tiny", salary_min=5_000), "ok": posting("ok", salary_min=900_000)}
    samples = [pay_sample(postings[pid], ex(pid), "INR") for pid in postings]
    kept, removed, method = remove_outliers([s for s in samples if s is not None], "INR")
    assert (method, removed, [s.posting_id for s in kept]) == ("sanity_bounds", ["tiny"], ["ok"])


def test_wide_pay_spread_caps_confidence_at_medium() -> None:
    pay = PayMetrics(currency="INR", sample_size=40, iqr_to_median=0.8)
    confidence = pay_confidence(pay)
    assert (confidence.level, confidence.reason) == (
        "Medium",
        "40 salaries, IQR/median 0.80 (wide spread)",
    )
    assert pay_confidence(pay.model_copy(update={"iqr_to_median": 0.4})).level == "High"


# ---------------------------------------------------------------------------
# Skills
# ---------------------------------------------------------------------------
def test_skills_are_merged_counted_once_per_posting_and_ranked() -> None:
    extractions = {
        "a": ex("a", skills=["SQL", "sql", "Tableau", "Power BI"]),
        "b": ex("b", skills=["SQL", "Tableu", "PowerBI"]),
        "c": ex("c", skills=["Postgres", "Excel"]),
        "d": ex("d"),
    }
    skills = skill_metrics(extractions)
    assert [(s.label, s.evidence_ids) for s in skills.top_skills] == [
        ("Power BI", ["a", "b"]), ("SQL", ["a", "b"]), ("Tableau", ["a", "b"]),
        ("Microsoft Excel", ["c"]), ("PostgreSQL", ["c"]),
    ]  # fmt: skip
    assert skills.top_skills[0].share == 0.5
    assert skills.merged_spellings["Tableau"] == ["Tableu"]
    assert skills.merged_spellings["Power BI"] == ["PowerBI"]
    assert (skills.analysed_count, skills.with_skills_count) == (4, 3)


def test_short_skill_names_are_never_fuzzy_merged() -> None:
    assert cluster_keys({"java": 3, "jira": 2, "r": 1, "c": 1}) == {
        "java": "java", "jira": "jira", "r": "r", "c": "c",
    }  # fmt: skip


def test_names_with_different_numbers_are_never_merged() -> None:
    counts = {"tool1": 2, "tool10": 1, "iso 9001": 1, "iso 27001": 1, "python 3": 1}
    assert set(cluster_keys(counts).values()) == set(counts)
    assert cluster_keys({"postgresql": 2, "postgressql": 1})["postgressql"] == "postgresql"


def test_skills_confidence_needs_a_dominant_skill() -> None:
    many = {f"p{i}": ex(f"p{i}", skills=[f"tool{i}"]) for i in range(40)}
    confidence = skills_confidence(skill_metrics(many))
    assert confidence.level == "Medium"
    assert confidence.reason.endswith("(no dominant skill)")
    sql = {f"p{i}": ex(f"p{i}", skills=["SQL"]) for i in range(40)}
    assert skills_confidence(skill_metrics(sql)).level == "High"


# ---------------------------------------------------------------------------
# Outlook
# ---------------------------------------------------------------------------
def test_weights_sum_to_one_and_cutoffs_are_inclusive_upwards() -> None:
    assert sum(WEIGHTS.values()) == pytest.approx(1.0)
    assert [label_for(x) for x in (0.0, 0.399, 0.4, 0.599, 0.6, 1.0)] == [
        "Favourable", "Favourable", "Competitive", "Competitive", "Hard to fill", "Hard to fill",
    ]  # fmt: skip


def test_outlook_records_every_signal_and_hand_checks_the_score() -> None:
    """Two postings, same employer, both fresh, both disclose pay, both ask for SQL.
    Difficulties: volume log10(1000)/3 = 1.0; specialisation 1 - 1 = 0; competition
    1 - 1 = 0; freshness 1.0; disclosure 1.0 -> 0.30 + 0 + 0 + 0.15 + 0.10 = 0.55."""
    postings = {pid: posting(pid, salary_min=900_000) for pid in ("a", "b")}
    extractions = {pid: ex(pid, skills=["SQL"]) for pid in postings}
    demand = demand_metrics(postings, extractions, market_size=1_000)
    pay, _ = pay_metrics(postings, extractions, "INR")
    outlook = hiring_outlook(demand, pay, skill_metrics(extractions))
    assert {s.name: s.difficulty for s in outlook.signals} == {
        "demand_volume": 1.0, "skill_specialisation": 0.0, "employer_competition": 0.0,
        "freshness": 1.0, "pay_disclosure": 1.0,
    }  # fmt: skip
    assert outlook.score == pytest.approx(0.55)
    assert outlook.label == "Competitive"


def test_single_posting_and_missing_signals_renormalise() -> None:
    postings = {"only": posting("only", company=None)}
    extractions = {"only": ex("only")}
    demand = demand_metrics(postings, extractions)
    pay, _ = pay_metrics(postings, extractions, "INR")
    skills = skill_metrics(extractions)
    outlook = hiring_outlook(demand, pay, skills)
    unscored = [s.name for s in outlook.signals if s.difficulty is None]
    assert unscored == ["skill_specialisation"]
    # volume log10(1)=0; competition 1-0 = 1; freshness 1; disclosure 0, over weight 0.75.
    assert outlook.score == pytest.approx((0 + 0.20 + 0.15 + 0) / 0.75)
    assert demand.median_age_days == 0
    assert demand.top_employers == []


def test_no_relevant_postings_gives_no_score() -> None:
    demand = demand_metrics({}, {})
    pay, _ = pay_metrics({}, {}, "INR")
    outlook = hiring_outlook(demand, pay, skill_metrics({}))
    assert (outlook.score, outlook.label) == (None, None)
