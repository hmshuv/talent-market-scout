"""Tests for every validator and field constraint in scout.schemas.

Each test names the rule it protects. Two ``xfail(strict=True)`` tests pin known gaps in the
current validators: they document the intended behaviour and turn red as soon as the gap is
fixed, forcing whoever fixes it to promote them to normal tests.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from scout.schemas import (
    BriefDraft,
    ClarityAssessment,
    HiringOutlook,
    HiringRequest,
    Insight,
    InsightDraft,
    MarketBrief,
    Posting,
    Recommendations,
    RunNotes,
    SalaryBand,
    SearchPlan,
)

# ---------------------------------------------------------------------------
# Builders: one valid instance each; tests override only the field under test.
# ---------------------------------------------------------------------------


def make_clarity(**overrides: Any) -> ClarityAssessment:
    data: dict[str, Any] = {
        "is_clear": True,
        "parsed": HiringRequest(raw_text="Data Analyst, Bangalore"),
    }
    return ClarityAssessment(**(data | overrides))


def make_plan(**overrides: Any) -> SearchPlan:
    data: dict[str, Any] = {
        "title_variants": ["data analyst"],
        "location": "Bangalore",
        "country_code": "in",
        "rationale": "Exact title is common in Indian postings.",
    }
    return SearchPlan(**(data | overrides))


def make_insight(**overrides: Any) -> Insight:
    data: dict[str, Any] = {
        "dimension": "demand",
        "statement": "42 postings in the last 30 days.",
        "confidence": "High",
        "confidence_reason": "42 postings",
        "posting_count": 2,
        "evidence_ids": ["a1", "a2"],
    }
    return Insight(**(data | overrides))


def make_band(**overrides: Any) -> SalaryBand:
    data: dict[str, Any] = {
        "currency": "INR",
        "p25": 600_000.0,
        "median": 800_000.0,
        "p75": 1_000_000.0,
        "sample_size": 25,
        "disclosure_rate": 0.4,
    }
    return SalaryBand(**(data | overrides))


def make_brief(**overrides: Any) -> MarketBrief:
    data: dict[str, Any] = {
        "role": "Data Analyst",
        "location": "Bangalore",
        "generated_at": datetime(2026, 12, 12, tzinfo=UTC),
        "summary": "Demand is strong. Pay is in line with the city median.",
        "insights": [make_insight()],
        "recommendations": Recommendations(suggested_title="Data Analyst", lead_skills=["SQL"]),
        "hiring_outlook": HiringOutlook(label="Competitive", reason="Many postings.", score=0.5),
        "run_notes": RunNotes(),
    }
    return MarketBrief(**(data | overrides))


def make_draft(**overrides: Any) -> BriefDraft:
    insight = InsightDraft(dimension="demand", statement="x", metric_key="demand.count")
    data: dict[str, Any] = {
        "summary": "Demand is strong.",
        "insights": [insight] * 3,
        "suggested_title": "Data Analyst",
        "lead_skills": ["SQL", "Excel", "Power BI"],
        "outlook_reason": "Many open roles.",
    }
    return BriefDraft(**(data | overrides))


# ---------------------------------------------------------------------------
# HiringRequest
# ---------------------------------------------------------------------------


def test_hiring_request_defaults_to_any_seniority_and_work_mode() -> None:
    req = HiringRequest(raw_text="Data Analyst")
    assert (req.seniority, req.work_mode, req.role, req.country_code) == ("any", "any", None, None)


@pytest.mark.parametrize("code", ["in", "us", "gb"])
def test_hiring_request_accepts_supported_countries(code: str) -> None:
    assert HiringRequest(raw_text="x", country_code=code).country_code == code


def test_hiring_request_rejects_unsupported_country() -> None:
    with pytest.raises(ValidationError, match="country_code"):
        HiringRequest(raw_text="x", country_code="de")


# ---------------------------------------------------------------------------
# ClarityAssessment.questions_iff_unclear
# ---------------------------------------------------------------------------


def test_unclear_request_without_questions_is_rejected() -> None:
    with pytest.raises(ValidationError, match="at least one question"):
        make_clarity(is_clear=False, questions=[])


def test_unclear_request_keeps_its_questions() -> None:
    result = make_clarity(is_clear=False, questions=["Which city?"])
    assert result.questions == ["Which city?"]


def test_clear_request_drops_stray_questions() -> None:
    result = make_clarity(is_clear=True, questions=["Which city?"])
    assert result.questions == []


def test_more_than_three_questions_is_rejected() -> None:
    with pytest.raises(ValidationError, match="at most 3"):
        make_clarity(is_clear=False, questions=["a?", "b?", "c?", "d?"])


def test_four_questions_rejected_even_when_clear() -> None:
    """Tricky case: the max_length check runs before the after-validator clears questions,
    so an LLM that says 'clear' but still lists 4 questions fails validation. The intake node
    must treat that as a retryable structured-output error."""
    with pytest.raises(ValidationError, match="at most 3"):
        make_clarity(is_clear=True, questions=["a?", "b?", "c?", "d?"])


# ---------------------------------------------------------------------------
# SearchPlan field constraints
# ---------------------------------------------------------------------------


def test_search_plan_defaults() -> None:
    plan = make_plan()
    assert (plan.max_days_old, plan.target_postings) == (30, 100)


@pytest.mark.parametrize("variants", [[], ["a", "b", "c", "d", "e", "f"]])
def test_search_plan_rejects_title_variant_count_outside_1_to_5(variants: list[str]) -> None:
    with pytest.raises(ValidationError, match="title_variants"):
        make_plan(title_variants=variants)


@pytest.mark.parametrize(("days", "ok"), [(0, False), (1, True), (180, True), (181, False)])
def test_search_plan_max_days_old_bounds(days: int, ok: bool) -> None:
    if ok:
        assert make_plan(max_days_old=days).max_days_old == days
    else:
        with pytest.raises(ValidationError, match="max_days_old"):
            make_plan(max_days_old=days)


@pytest.mark.parametrize(("target", "ok"), [(9, False), (10, True), (500, True), (501, False)])
def test_search_plan_target_postings_bounds(target: int, ok: bool) -> None:
    if ok:
        assert make_plan(target_postings=target).target_postings == target
    else:
        with pytest.raises(ValidationError, match="target_postings"):
            make_plan(target_postings=target)


# ---------------------------------------------------------------------------
# Posting: parsing raw Adzuna values
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("raw", "expected"), [("1", True), ("0", False), (1, True), (0, False)])
def test_posting_coerces_adzuna_salary_is_predicted_flag(raw: object, expected: bool) -> None:
    """Adzuna sends salary_is_predicted as the string "1"/"0"; it must become a real bool
    because pay statistics exclude predicted salaries."""
    assert Posting(id="1", title="t", salary_is_predicted=raw).salary_is_predicted is expected


def test_posting_parses_adzuna_iso_timestamp() -> None:
    posting = Posting(id="1", title="t", created="2026-12-01T09:30:00Z")
    assert posting.created == datetime(2026, 12, 1, 9, 30, tzinfo=UTC)


# ---------------------------------------------------------------------------
# Insight.count_matches_evidence
# ---------------------------------------------------------------------------


def test_insight_with_matching_count_and_evidence_is_valid() -> None:
    assert make_insight().posting_count == 2


def test_insight_count_mismatch_is_rejected() -> None:
    with pytest.raises(ValidationError, match="posting_count must equal"):
        make_insight(posting_count=3, evidence_ids=["a1", "a2"])


def test_insight_negative_count_is_rejected() -> None:
    with pytest.raises(ValidationError, match="posting_count"):
        make_insight(posting_count=-1, evidence_ids=[])


@pytest.mark.parametrize("confidence", ["high", "Very High", ""])
def test_insight_confidence_must_be_a_known_label(confidence: str) -> None:
    with pytest.raises(ValidationError, match="confidence"):
        make_insight(confidence=confidence)


@pytest.mark.xfail(
    reason="Known gap: the validator only runs when evidence_ids is non-empty, "
    "so a count with no evidence is accepted (breaks 'every number is traceable').",
)
def test_insight_count_without_evidence_should_be_rejected() -> None:
    with pytest.raises(ValidationError):
        make_insight(posting_count=42, evidence_ids=[])


# ---------------------------------------------------------------------------
# SalaryBand.ordered and field constraints
# ---------------------------------------------------------------------------


def test_salary_band_accepts_ordered_percentiles() -> None:
    assert make_band().median == 800_000.0


def test_salary_band_accepts_equal_percentiles() -> None:
    assert make_band(p25=5.0, median=5.0, p75=5.0).p75 == 5.0


@pytest.mark.parametrize(
    ("p25", "median", "p75"),
    [(9.0, 8.0, 10.0), (6.0, 11.0, 10.0), (10.0, 8.0, 6.0)],
)
def test_salary_band_rejects_unordered_percentiles(p25: float, median: float, p75: float) -> None:
    with pytest.raises(ValidationError, match="p25 <= median <= p75"):
        make_band(p25=p25, median=median, p75=p75)


@pytest.mark.parametrize("rate", [-0.01, 1.01])
def test_salary_band_disclosure_rate_must_be_a_share(rate: float) -> None:
    with pytest.raises(ValidationError, match="disclosure_rate"):
        make_band(disclosure_rate=rate)


def test_salary_band_rejects_negative_sample_size() -> None:
    with pytest.raises(ValidationError, match="sample_size"):
        make_band(sample_size=-1)


# ---------------------------------------------------------------------------
# Recommendations / HiringOutlook field constraints
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("skills", [[], [f"s{i}" for i in range(9)]])
def test_recommendations_lead_skills_must_be_1_to_8(skills: list[str]) -> None:
    with pytest.raises(ValidationError, match="lead_skills"):
        Recommendations(suggested_title="Data Analyst", lead_skills=skills)


def test_recommendations_salary_band_is_optional() -> None:
    recs = Recommendations(suggested_title="Data Analyst", lead_skills=["SQL"])
    assert recs.salary_band is None


@pytest.mark.parametrize("score", [-0.1, 1.1])
def test_outlook_score_must_be_between_0_and_1(score: float) -> None:
    with pytest.raises(ValidationError, match="score"):
        HiringOutlook(label="Competitive", reason="r", score=score)


def test_outlook_label_must_be_known() -> None:
    with pytest.raises(ValidationError, match="label"):
        HiringOutlook(label="Easy", reason="r", score=0.2)


# ---------------------------------------------------------------------------
# MarketBrief.two_or_three_sentences and insights constraint
# ---------------------------------------------------------------------------


def test_brief_summary_is_stripped() -> None:
    brief = make_brief(summary="  Demand is strong. Pay is flat.  ")
    assert brief.summary == "Demand is strong. Pay is flat."


def test_brief_summary_without_sentence_end_is_rejected() -> None:
    with pytest.raises(ValidationError, match="2-3 sentences"):
        make_brief(summary="Demand is strong")


def test_brief_summary_with_five_sentences_is_rejected() -> None:
    with pytest.raises(ValidationError, match="2-3 sentences"):
        make_brief(summary="One. Two. Three. Four. Five.")


def test_brief_requires_at_least_one_insight() -> None:
    with pytest.raises(ValidationError, match="insights"):
        make_brief(insights=[])


def test_brief_round_trips_through_json() -> None:
    """The brief is written to disk as JSON and checkpointed; it must survive a round trip."""
    brief = make_brief()
    assert MarketBrief.model_validate_json(brief.model_dump_json()) == brief


@pytest.mark.xfail(
    reason="Known gap: the validator counts '.', '!' and '?' characters, so decimal figures "
    "('8.5') count as sentence ends and a valid 3-sentence summary with figures is rejected.",
)
def test_brief_summary_with_decimal_figures_should_be_accepted() -> None:
    summary = "Median pay is 8.5 LPA. The middle half earns 6.2 to 11.4 LPA. Demand is high."
    assert make_brief(summary=summary).summary == summary


@pytest.mark.xfail(
    reason="Known gap: the field asks for 2-3 sentences but the validator accepts 1 to 4.",
)
def test_brief_summary_with_one_sentence_should_be_rejected() -> None:
    with pytest.raises(ValidationError):
        make_brief(summary="Demand is strong.")


# ---------------------------------------------------------------------------
# BriefDraft field constraints (the write_brief structured-output target)
# ---------------------------------------------------------------------------


def test_brief_draft_valid() -> None:
    assert len(make_draft().insights) == 3


@pytest.mark.parametrize("n", [2, 9])
def test_brief_draft_insights_must_be_3_to_8(n: int) -> None:
    insight = InsightDraft(dimension="skills", statement="x", metric_key="skills.top")
    with pytest.raises(ValidationError, match="insights"):
        make_draft(insights=[insight] * n)


@pytest.mark.parametrize("n", [2, 9])
def test_brief_draft_lead_skills_must_be_3_to_8(n: int) -> None:
    with pytest.raises(ValidationError, match="lead_skills"):
        make_draft(lead_skills=[f"s{i}" for i in range(n)])


def test_insight_draft_dimension_must_be_known() -> None:
    with pytest.raises(ValidationError, match="dimension"):
        InsightDraft(dimension="culture", statement="x", metric_key="k")
