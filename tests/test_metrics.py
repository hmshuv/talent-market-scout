"""Analysis maths: demand, pay, skills, confidence and outlook, checked against hand counts.

The fixture tests use the 50 synthetic Bangalore postings (shaped like a real recording); the
expected values in them were worked out by hand from the fixture (see the comments next to each).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from scout.analysis.coverage import cap, coverage, metric_coverage
from scout.analysis.demand import demand_metrics, dominant_seniority
from scout.analysis.salary import pay_metrics, pay_sample, remove_outliers
from scout.analysis.scoring import (
    WEIGHTS,
    hiring_outlook,
    label_for,
    pay_confidence,
    skills_confidence,
)
from scout.analysis.skill_stats import TRUNCATION_ASSUMPTION, cluster_keys, skill_metrics
from scout.brief.facts import build_facts
from scout.nodes.compute_metrics import build_metrics
from scout.schemas import (
    HiringRequest,
    MetricConfidence,
    PayMetrics,
    Posting,
    PostingExtraction,
    SearchPlan,
)
from scout.sources.adzuna import parse_postings
from tests.brief_fixture import fixture_state

FIXTURE = Path(__file__).parent / "fixtures" / "adzuna" / "aef7492f86fcec2d.json"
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
# The synthetic fixture, checked by hand
# ---------------------------------------------------------------------------
def test_fixture_pay_matches_hand_calculation(fixture_postings: dict[str, Posting]) -> None:
    """Six listed (non-predicted) salaries; midpoints in INR lakh: 16, 14.5, 11, 11, 6, 19.5.
    Sorted 6, 11, 11, 14.5, 16, 19.5 -> linear quartiles 11, 12.75, 15.625."""
    pay, warnings = pay_metrics(fixture_postings, all_relevant(fixture_postings), "INR")
    assert pay.sample_size == 6
    assert (pay.p25, pay.median, pay.p75) == pytest.approx((1_100_000, 1_275_000, 1_562_500))
    assert pay.iqr_to_median == pytest.approx(462_500 / 1_275_000)
    assert (pay.disclosed_count, pay.disclosure_rate) == (6, pytest.approx(0.12))
    assert pay.source_split == {"listed": 6}
    assert pay.predicted_excluded_ids == []
    assert pay.outlier_method == "sanity_bounds", "n = 6 < 8, so no IQR fences"
    assert "8000000035" in pay.evidence_ids
    assert warnings == []
    assert pay_confidence(pay).level == "Low"


def test_fixture_demand_matches_hand_counts(fixture_postings: dict[str, Posting]) -> None:
    """Hand count: 44 employers; Lumen Analytics Labs has 3 postings; Marketlens Research,
    Northgate Systems, Orbit Digital and TalentHive 2 each, so the top 5 hold 11 of 50."""
    demand = demand_metrics(fixture_postings, all_relevant(fixture_postings), market_size=211)
    assert demand.relevant_count == 50
    assert demand.unique_employers == 44
    assert [(e.label, e.count) for e in demand.top_employers] == [
        ("Lumen Analytics Labs", 3), ("Marketlens Research", 2), ("Northgate Systems", 2),
        ("Orbit Digital", 2), ("TalentHive", 2),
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
    assert pay.source_split == {"stated": 3, "listed": 1}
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
    assert pay.source_split == {"stated": 1, "listed": 1}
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
    assert skills.top_skills[0].share == pytest.approx(2 / 3)  # 2 of 3 postings that list skills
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
    """SQL in 30 of 120 postings (25%): enough postings, but no skill most of them share."""
    spread = {f"p{i}": ex(f"p{i}", skills=["SQL" if i < 30 else f"tool{i}"]) for i in range(120)}
    confidence = skills_confidence(skill_metrics(spread))
    assert confidence.level == "Medium"
    assert confidence.reason.endswith("(no dominant skill)")
    sql = {f"p{i}": ex(f"p{i}", skills=["SQL"]) for i in range(40)}
    assert skills_confidence(skill_metrics(sql)).level == "High"


def test_skills_confidence_is_low_when_the_top_skill_rests_on_few_postings() -> None:
    distinct = {f"p{i}": ex(f"p{i}", skills=[f"tool{i}"]) for i in range(40)}
    assert skills_confidence(skill_metrics(distinct)).level == "Low"


# ---------------------------------------------------------------------------
# Outlook
# ---------------------------------------------------------------------------
def test_weights_sum_to_one_and_cutoffs_are_inclusive_upwards() -> None:
    assert sum(WEIGHTS.values()) == pytest.approx(1.0)
    assert [label_for(x) for x in (0.0, 0.399, 0.4, 0.599, 0.6, 1.0)] == [
        "Favourable", "Favourable", "Competitive", "Competitive", "Hard to fill", "Hard to fill",
    ]  # fmt: skip


def test_outlook_records_every_signal_and_hand_checks_the_score() -> None:
    """30 fresh postings from one employer, all paying 9 LPA and asking for SQL; 2,000 ads.
    Difficulties: market size 0 (2,000 ads is common); freshness 1.0; specialisation
    1 - 1 = 0; pay spread 1 - 0/0.5 = 1.0; employer spread 1 - 1 = 0.
    Score = 0.30*0 + 0.35*1 + 0.20*0 + 0.10*1 + 0.05*0 = 0.45."""
    postings = {f"p{i}": posting(f"p{i}", salary_min=900_000) for i in range(30)}
    extractions = {pid: ex(pid, skills=["SQL"]) for pid in postings}
    demand = demand_metrics(postings, extractions, market_size=2_000)
    pay, _ = pay_metrics(postings, extractions, "INR")
    outlook = hiring_outlook(demand, pay, skill_metrics(extractions))
    assert {s.name: s.difficulty for s in outlook.signals} == {
        "market_size": 0.0, "freshness": 1.0, "skill_specialisation": 0.0,
        "pay_spread": 1.0, "employer_spread": 0.0,
    }  # fmt: skip
    assert outlook.score == pytest.approx(0.45)
    assert outlook.label == "Competitive"
    assert outlook.confidence.level == "High"


def test_market_size_curve_is_logarithmic_between_niche_and_common() -> None:
    """20 ads or fewer is niche (1.0), 2,000 or more common (0.0), 200 in the middle."""
    one = {"a": posting("a")}
    difficulty = {
        size: hiring_outlook(
            demand_metrics(one, {"a": ex("a")}, market_size=size),
            pay_metrics(one, {"a": ex("a")}, "INR").metrics,
            skill_metrics({"a": ex("a")}),
        )
        .signals[0]
        .difficulty
        for size in (5, 20, 200, 2_000, 50_000)
    }
    assert difficulty == pytest.approx({5: 1.0, 20: 1.0, 200: 0.5, 2_000: 0.0, 50_000: 0.0})


def test_single_posting_has_no_market_size() -> None:
    """Every other signal needs 10+ data points (30+ for skills), so one posting leaves them
    out rather than letting a single ad decide freshness or spread."""
    postings = {"only": posting("only", company=None)}
    extractions = {"only": ex("only")}
    demand = demand_metrics(postings, extractions)
    pay, _ = pay_metrics(postings, extractions, "INR")
    outlook = hiring_outlook(demand, pay, skill_metrics(extractions))
    scored = {s.name: s.difficulty for s in outlook.signals if s.difficulty is not None}
    assert scored == {}
    assert outlook.score is None
    assert (outlook.confidence.level, outlook.confidence.reason) == (
        "Low", "0 of 5 signals had enough data",
    )  # fmt: skip
    assert demand.median_age_days == 0
    assert demand.top_employers == []


def test_skills_confidence_uses_postings_that_list_skills() -> None:
    """12 postings list skills (of 50) and the top skill is in 4 of them: Low, and the
    share is 4/12, not 4/50."""
    extractions = {f"p{i}": ex(f"p{i}") for i in range(50)}
    for i in range(12):
        extractions[f"p{i}"] = ex(f"p{i}", skills=["SQL" if i < 4 else f"tool{i}"])
    skills = skill_metrics(extractions)
    assert (skills.top_skills[0].label, skills.top_skills[0].count) == ("SQL", 4)
    assert skills.top_skills[0].share == pytest.approx(4 / 12)
    confidence = skills_confidence(skills)
    assert (confidence.level, confidence.reason) == (
        "Low",
        "12 postings list skills, top skill in 4 of 12",
    )


def test_no_relevant_postings_gives_no_score() -> None:
    demand = demand_metrics({}, {})
    pay, _ = pay_metrics({}, {}, "INR")
    outlook = hiring_outlook(demand, pay, skill_metrics({}))
    assert (outlook.score, outlook.label) == (None, None)


# ---------------------------------------------------------------------------
# Seniority context and coverage
# ---------------------------------------------------------------------------
def _levels(**counts: int) -> dict[str, list[str]]:
    return {level: [f"{level}{i}" for i in range(n)] for level, n in counts.items()}


def test_dominant_seniority_is_measured_over_postings_that_state_a_level() -> None:
    """The fixture's mix: 29 unstated, 16 senior, 3 lead, 2 mid -> senior in 16 of 21 (76%)."""
    top = dominant_seniority(_levels(any=29, senior=16, lead=3, mid=2))
    assert top is not None
    assert (top.label, top.count, round(top.share, 2)) == ("senior", 16, 0.76)


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        ({"senior": 6, "mid": 4}, "senior"),  # exactly 60%: dominant
        ({"senior": 5, "mid": 4, "lead": 1}, None),  # 50%: a mix, not a skew
        ({"any": 40}, None),  # nobody states a level
    ],
)
def test_dominant_seniority_threshold(counts: dict[str, int], expected: str | None) -> None:
    top = dominant_seniority(_levels(**counts))
    assert (top.label if top else None) == expected


def test_below_the_floor_is_a_data_gap_with_a_run_note() -> None:
    gap = coverage("work_mode", 2, 50)
    assert (gap.eligible, gap.caveat) == (False, None)
    assert gap.gap_note == "work mode not stated in 96% of postings (48 of 50); too few to report"
    assert not coverage("pay", 4, 10).eligible, "40% coverage, but only 4 salaries"
    assert coverage("skills", 0, 0).gap_note is None  # nothing analysed: no gap to report


def test_under_30_percent_is_shown_but_demoted_with_its_caveat() -> None:
    """Bangalore's pay: 7 salaries of 50 postings is reported, but only as a rough guide."""
    shown = coverage("pay", 7, 50)
    assert (shown.eligible, shown.demoted, shown.gap_note) == (True, True, None)
    assert shown.caveat == "based on only 7 salaries, so treat it as a rough guide"
    full = coverage("pay", 15, 50)  # exactly 30%
    assert (full.eligible, full.demoted, full.caveat) == (True, False, None)


def test_demoted_coverage_caps_confidence_at_low() -> None:
    high = MetricConfidence(level="High", reason="40 salaries")
    capped = cap(high, coverage("pay", 40, 200))
    assert (capped.level, capped.reason) == (
        "Low", "40 salaries; based on only 40 salaries, so treat it as a rough guide",
    )  # fmt: skip
    assert cap(high, coverage("pay", 40, 100)) == high


def test_skills_need_a_skill_named_in_three_postings() -> None:
    """Six postings list skills, but no skill appears in more than two: nothing common."""
    extractions = {f"p{i}": ex(f"p{i}", skills=[f"tool{i // 2}"]) for i in range(6)}
    postings = {pid: posting(pid) for pid in extractions}
    demand = demand_metrics(postings, extractions)
    pay, _ = pay_metrics(postings, extractions, "INR")
    skills = metric_coverage(demand, pay, skill_metrics(extractions))["skills"]
    assert (skills.with_data, skills.eligible) == (6, False)


def test_metric_coverage_counts_stated_values_only() -> None:
    """'any' is the extractor's 'not stated', so it does not count as data."""
    postings = {f"p{i}": posting(f"p{i}", company=None if i == 0 else "Acme") for i in range(10)}
    extractions = {
        pid: ex(pid, seniority="senior" if i < 2 else "any", skills=["SQL"] if i < 5 else [])
        for i, pid in enumerate(postings)
    }
    demand = demand_metrics(postings, extractions)
    pay, _ = pay_metrics(postings, extractions, "INR")
    result = metric_coverage(demand, pay, skill_metrics(extractions))
    assert {key: c.with_data for key, c in result.items()} == {
        "pay": 0, "skills": 5, "seniority": 2, "work_mode": 0, "posting_age": 10, "employer": 9,
        "top_employers": 9,
    }  # fmt: skip
    assert [key for key, c in result.items() if not c.eligible] == ["pay", "seniority", "work_mode"]


def test_capping_twice_does_not_repeat_the_caveat() -> None:
    thin = coverage("pay", 7, 50)
    once = cap(MetricConfidence(level="Medium", reason="7 salaries"), thin)
    assert cap(once, thin) == once


def test_with_no_repeat_employer_there_are_no_top_employers_and_a_gap_says_so() -> None:
    """One ad each means every employer ties; naming five of them would mean nothing."""
    postings = {f"p{i}": posting(f"p{i}", company=f"Firm {i}") for i in range(10)}
    extractions = {pid: ex(pid) for pid in postings}
    demand = demand_metrics(postings, extractions)
    pay, _ = pay_metrics(postings, extractions, "INR")
    top = metric_coverage(demand, pay, skill_metrics(extractions))["top_employers"]
    assert not top.eligible
    assert top.gap_note == (
        "no employer posted more than one of the 10 postings; no top employers to name"
    )
    state = fixture_state()
    for pid, posting_ in state["postings"].items():
        state["postings"][pid] = posting_.model_copy(update={"company": f"Firm {pid}"})
    facts = build_facts(build_metrics(state)[0])
    assert not any(key.startswith("demand.top_employers") for key in facts)
    assert "demand.unique_employers" in facts


# ---------------------------------------------------------------------------
# Skill basis: full-text postings when there are enough
# ---------------------------------------------------------------------------
def mixed_state(full_text: int, snippets: int) -> dict[str, Any]:
    """Full-text ads ask for SQL and dbt; snippets mostly name nothing, one names Excel."""
    postings, extractions = {}, {}
    for i in range(full_text):
        pid = f"jsearch-{i:010x}"
        postings[pid] = Posting(id=pid, title="Data Analyst", source="jsearch", full_text=True)
        extractions[pid] = ex(pid, skills=["SQL", "dbt"] if i % 2 else ["SQL"])
    for i in range(snippets):
        pid = str(9_000_000_000 + i)
        postings[pid] = Posting(id=pid, title="Data Analyst")
        extractions[pid] = ex(pid, skills=["Excel"] if i == 0 else [])
    plan = SearchPlan(title_variants=["data analyst"], location="Pune", country_code="in",
                      rationale="r")  # fmt: skip
    return {"postings": postings, "extractions": extractions, "plan": plan,
            "request": HiringRequest(raw_text="Data Analyst, Pune")}  # fmt: skip


def test_skill_shares_use_only_full_text_postings_when_there_are_20() -> None:
    metrics = build_metrics(mixed_state(full_text=20, snippets=30))[0]
    skills = metrics.skills
    assert (skills.basis, skills.analysed_count, skills.with_skills_count) == ("full_text", 20, 20)
    assert [(s.label, s.count, s.share) for s in skills.top_skills] == [
        ("SQL", 20, 1.0), ("dbt", 10, 0.5),
    ]  # fmt: skip
    assert "Excel" not in {s.label for s in skills.top_skills}, "snippets are left out"
    assert metrics.confidence["skills"].reason.endswith("; from 20 full-text postings")
    assert metrics.assumptions[-1].startswith("Skill shares are counted over the 20 postings")
    facts = build_facts(metrics)
    assert facts["skills.listing_count"].text == "20 of 20 full-text postings list skills"
    assert metrics.coverage["skills"].base == 20


def test_under_20_full_text_postings_every_posting_counts_with_the_snippet_caveat() -> None:
    metrics = build_metrics(mixed_state(full_text=19, snippets=30))[0]
    skills = metrics.skills
    assert (skills.basis, skills.analysed_count, skills.with_skills_count) == ("all", 49, 20)
    assert "full-text" not in metrics.confidence["skills"].reason
    assert metrics.assumptions[-1] == TRUNCATION_ASSUMPTION
    assert build_facts(metrics)["skills.listing_count"].text == "20 of 49 postings list skills"


def test_without_snippets_there_is_no_snippet_caveat() -> None:
    metrics = build_metrics(mixed_state(full_text=10, snippets=0))[0]
    assert metrics.skills.basis == "all"
    assert TRUNCATION_ASSUMPTION not in metrics.assumptions


@pytest.mark.parametrize("size", [19, 29])
def test_jsearch_only_reference_drops_market_size(size):
    """Fourteen-day freshness and employer spread are the only available signals."""
    jobs = {
        str(i): posting(str(i), 0 if i < 10 else 25, company=f"Firm {i}", source="jsearch")
        for i in range(size)
    }
    extracted = all_relevant(jobs)
    demand = demand_metrics(jobs, extracted)
    outlook = hiring_outlook(
        demand, pay_metrics(jobs, extracted, "INR").metrics, skill_metrics(extracted)
    )
    market = next(s for s in outlook.signals if s.name == "market_size")
    assert market.value is None
    assert market.difficulty is None
    assert "unknown" in market.explanation
    assert outlook.score == pytest.approx((0.35 * 10 / size + 0.05 * (1 - 5 / size)) / 0.40)


@pytest.mark.parametrize(
    ("role", "repeat"),
    [
        ("AI Engineer", "Artificial Intelligence"),
        ("Data Analyst", "Data Analysis"),
        ("Senior Product Manager", "Product Management"),
    ],
)
def test_role_only_mentions_do_not_inflate_skill_denominator(role, repeat):
    skills = skill_metrics(
        {"a": ex("a", skills=[repeat]), "b": ex("b", skills=[repeat, "SQL"])}, role=role
    )
    assert skills.with_skills_ids == ["b"]
    assert [(s.label, s.share) for s in skills.top_skills] == [("SQL", 1.0)]
