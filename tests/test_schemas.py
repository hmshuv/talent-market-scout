"""Tests for every validator and field constraint in scout.schemas.

Each test names the rule it protects.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from scout.schemas import (
    MAX_CLARIFY_QUESTIONS,
    MAX_TITLE_VARIANTS,
    AdTip,
    BatchExtraction,
    BriefDraft,
    ClarityAssessment,
    HiringOutlook,
    HiringRequest,
    Insight,
    InsightDraft,
    MarketBrief,
    Posting,
    PostingExtraction,
    Recommendations,
    RunNotes,
    SalaryBand,
    SearchPlan,
    count_sentences,
    verify_extraction,
)

# ---------------------------------------------------------------------------
# Builders: one valid instance each; tests override only the field under test.
# ---------------------------------------------------------------------------


def make_clarity(**overrides: Any) -> ClarityAssessment:
    """Questions may be given as plain text: each becomes a location question."""
    data: dict[str, Any] = {
        "is_clear": True,
        "parsed": HiringRequest(raw_text="Data Analyst, Bangalore"),
    }
    questions = overrides.pop("questions", [])
    data["questions"] = [{"about": "location", "text": q} for q in questions]
    return ClarityAssessment(**(data | overrides))


def texts(result: ClarityAssessment) -> list[str]:
    return [q.text for q in result.questions]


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
    insight = InsightDraft(dimension="demand", statement="x", metric_keys=["demand.count"])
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


def test_hiring_request_reads_an_unknown_country_code_as_not_known_yet() -> None:
    """The model's parse must not fail on a code outside the knowledge base: intake then
    explains from the place's name. A known code is normalised to lower case."""
    assert HiringRequest(raw_text="x", country_code="xx").country_code is None
    assert HiringRequest(raw_text="x", country_code="SE").country_code == "se"


def test_a_plan_only_takes_a_country_the_knowledge_base_knows() -> None:
    plan = {"title_variants": ["a"], "location": "x", "rationale": "r"}
    with pytest.raises(ValidationError, match="not a country code the scout knows"):
        SearchPlan(**plan, country_code="xx")
    sweden = SearchPlan(**plan, country_code="se", location_scope="country")
    assert sweden.location == "Sweden", "a country-wide plan is named from the knowledge base"


# ---------------------------------------------------------------------------
# ClarityAssessment.questions_iff_unclear
# ---------------------------------------------------------------------------


def test_unclear_request_without_questions_is_rejected() -> None:
    with pytest.raises(ValidationError, match="at least one question"):
        make_clarity(is_clear=False, questions=[])


def test_unclear_request_keeps_its_questions() -> None:
    result = make_clarity(is_clear=False, questions=["Which city?"])
    assert texts(result) == ["Which city?"]


def test_clear_request_drops_stray_questions() -> None:
    result = make_clarity(is_clear=True, questions=["Which city?"])
    assert texts(result) == []


def test_unclear_request_with_only_blank_questions_is_rejected() -> None:
    """Blank strings are not questions; with none left there is nothing to ask."""
    with pytest.raises(ValidationError, match="at least one question"):
        make_clarity(is_clear=False, questions=["", "   "])


def test_blank_questions_are_dropped_and_text_stripped() -> None:
    result = make_clarity(is_clear=False, questions=["  Which city? ", "", "Which level?"])
    assert texts(result) == ["Which city?", "Which level?"]


def test_extra_questions_are_trimmed_to_the_first_three() -> None:
    """Over-generation is repaired, not rejected: a retry would cost an LLM call."""
    result = make_clarity(is_clear=False, questions=["a?", "b?", "c?", "d?", "e?"])
    assert texts(result) == ["a?", "b?", "c?"]
    assert len(result.questions) == MAX_CLARIFY_QUESTIONS


def test_clear_request_with_many_questions_is_repaired_not_rejected() -> None:
    """Tricky case: the LLM says 'clear' but still lists 4 questions. The verdict wins."""
    result = make_clarity(is_clear=True, questions=["a?", "b?", "c?", "d?"])
    assert texts(result) == []


def test_question_topics_survive_repair() -> None:
    result = ClarityAssessment(
        is_clear=False,
        questions=[{"about": "role", "text": " Which kind? "}],
        parsed=HiringRequest(raw_text="engineer"),
    )
    assert [(q.about, q.text) for q in result.questions] == [("role", "Which kind?")]


def test_questions_have_no_length_limit_in_llm_schema() -> None:
    """The limit is enforced by repair, so the schema sent to the LLM must not reject 4+."""
    schema = ClarityAssessment.model_json_schema()
    assert "maxItems" not in schema["properties"]["questions"]


# ---------------------------------------------------------------------------
# SearchPlan field constraints
# ---------------------------------------------------------------------------


def test_search_plan_defaults() -> None:
    plan = make_plan()
    assert (plan.max_days_old, plan.target_postings) == (30, 100)


@pytest.mark.parametrize("variants", [[], ["", "   "]])
def test_search_plan_needs_at_least_one_non_blank_variant(variants: list[str]) -> None:
    with pytest.raises(ValidationError, match="title_variants"):
        make_plan(title_variants=variants)


def test_search_plan_trims_variants_to_three_most_specific_first() -> None:
    """Each variant costs Adzuna calls: extras are trimmed, not rejected (no LLM retry)."""
    plan = make_plan(title_variants=["data analyst", "bi analyst", "sql analyst", "analyst"])
    assert plan.title_variants == ["data analyst", "bi analyst", "sql analyst"]
    assert len(plan.title_variants) == MAX_TITLE_VARIANTS


def test_search_plan_drops_blank_and_duplicate_variants_before_trimming() -> None:
    """Tricky case: a duplicate must not use up one of the three slots."""
    plan = make_plan(
        title_variants=[" Data Analyst ", "data analyst", "", "BI Analyst", "SQL analyst", "x"]
    )
    assert plan.title_variants == ["Data Analyst", "BI Analyst", "SQL analyst"]


def test_search_plan_variant_limit_is_not_in_llm_schema() -> None:
    schema = SearchPlan.model_json_schema()
    assert "maxItems" not in schema["properties"]["title_variants"]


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


def test_insight_count_without_evidence_is_rejected() -> None:
    """Every number is traceable: a non-zero count needs the posting ids behind it."""
    with pytest.raises(ValidationError, match="Only a zero count may have empty evidence"):
        make_insight(posting_count=42, evidence_ids=[])


def test_insight_zero_count_with_no_evidence_is_valid() -> None:
    assert make_insight(posting_count=0, evidence_ids=[]).evidence_ids == []


def test_insight_zero_count_with_evidence_is_rejected() -> None:
    with pytest.raises(ValidationError, match="posting_count must equal"):
        make_insight(posting_count=0, evidence_ids=["a1"])


def test_insight_duplicate_evidence_ids_are_rejected() -> None:
    """Duplicates would let a count overstate how many distinct postings back a claim."""
    with pytest.raises(ValidationError, match="duplicates"):
        make_insight(posting_count=2, evidence_ids=["a1", "a1"])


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


def test_recommendations_lead_skills_at_most_8() -> None:
    with pytest.raises(ValidationError, match="lead_skills"):
        Recommendations(suggested_title="Data Analyst", lead_skills=[f"s{i}" for i in range(9)])


def test_recommendations_lead_skills_may_be_empty_when_skills_are_a_data_gap() -> None:
    assert Recommendations(suggested_title="Data Analyst").lead_skills == []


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


@pytest.mark.parametrize(
    "summary",
    [
        "Demand is strong. Pay is flat.",
        "Demand is strong! Is pay rising? Not yet.",
        # decimals
        "Median pay is 8.5 LPA. The middle half earns 6.2 to 11.4 LPA. Demand is high.",
        # currency with a decimal
        "Median pay is ₹12.5L a year. Few postings disclose pay.",
        # abbreviations mid-sentence
        "Employers ask for BI tools, e.g. Power BI and Tableau. Demand is steady.",
        "We found approx. 40 postings. Most are in Whitefield, i.e. the east of the city.",
        # no space after the final full stop, trailing whitespace
        "Demand is strong. Pay is flat.\n",
    ],
)
def test_brief_summary_accepts_two_or_three_sentences(summary: str) -> None:
    assert make_brief(summary=summary).summary == summary.strip()


@pytest.mark.parametrize(
    ("summary", "sentences"),
    [
        ("Demand is strong", 1),
        ("Demand is strong.", 1),
        ("Median pay is ₹12.5L, e.g. for 3 years of experience.", 1),
        ("One. Two. Three. Four.", 4),
        ("Pay is 8.5 LPA. Demand is high. Remote is rare. Hiring is fast.", 4),
    ],
)
def test_brief_summary_outside_two_to_three_sentences_is_rejected(
    summary: str, sentences: int
) -> None:
    with pytest.raises(ValidationError, match=f"2-3 sentences, got {sentences}"):
        make_brief(summary=summary)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", 0),
        ("   ", 0),
        ("No punctuation at all", 1),
        ("Wait... really? Yes!", 3),
        ("Version 2.0 shipped. It works.", 2),
        ("Skills: SQL, Excel, etc. Demand is high.", 2),
        ("E.G. upper-case abbreviations count too. Fine.", 2),
    ],
)
def test_count_sentences(text: str, expected: int) -> None:
    assert count_sentences(text) == expected


def test_brief_requires_at_least_one_insight() -> None:
    with pytest.raises(ValidationError, match="insights"):
        make_brief(insights=[])


def test_brief_round_trips_through_json() -> None:
    """The brief is written to disk as JSON and checkpointed; it must survive a round trip."""
    brief = make_brief()
    assert MarketBrief.model_validate_json(brief.model_dump_json()) == brief


# ---------------------------------------------------------------------------
# BriefDraft field constraints (the write_brief structured-output target)
# ---------------------------------------------------------------------------


def test_brief_draft_valid() -> None:
    assert len(make_draft().insights) == 3


@pytest.mark.parametrize("n", [2, 9])
def test_brief_draft_insights_must_be_3_to_8(n: int) -> None:
    insight = InsightDraft(dimension="skills", statement="x", metric_keys=["skills.top"])
    with pytest.raises(ValidationError, match="insights"):
        make_draft(insights=[insight] * n)


def test_brief_draft_lead_skills_at_most_8() -> None:
    with pytest.raises(ValidationError, match="lead_skills"):
        make_draft(lead_skills=[f"s{i}" for i in range(9)])


def test_api_count_insight_cites_its_query_not_posting_ids() -> None:
    """'211 ads listed on Adzuna; 50 analysed': the total has no ids, the sample does."""
    ids = [f"p{i}" for i in range(50)]
    insight = make_insight(
        statement="211 ads listed on Adzuna; 50 analysed.",
        posting_count=50,
        evidence_ids=ids,
        source="api_count",
        market_total=211,
        query='Adzuna search: "Data Analyst" in Bangalore, India, last 30 days',
    )
    assert (insight.market_total, insight.posting_count) == (211, 50)


@pytest.mark.parametrize(
    "fields",
    [
        {"source": "api_count", "market_total": 211},  # no query
        {"source": "api_count", "query": "q"},  # no total
        {"market_total": 211, "query": "q"},  # a total on a postings insight
    ],
)
def test_market_total_only_on_cited_api_count_insights(fields: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match="market_total and query"):
        make_insight(**fields)


def test_every_outlook_carries_the_supply_caveat() -> None:
    outlook = HiringOutlook(label="Competitive", reason="r", score=0.5)
    assert outlook.caveat == (
        "We can see how many companies are hiring, not how many people are looking."
    )


def test_insight_draft_dimension_must_be_known() -> None:
    with pytest.raises(ValidationError, match="dimension"):
        InsightDraft(dimension="culture", statement="x", metric_keys=["k"])


# ---------------------------------------------------------------------------
# PostingExtraction.grounded_in_posting: stated salary (via verify_extraction)
# ---------------------------------------------------------------------------
DESCRIPTION = (
    "We are hiring a Data Analyst in Bangalore. Skills: SQL, Power BI.\n"
    "Compensation:   ₹8-12 LPA  plus benefits. Apply now."
)


def extraction(**salary: Any) -> BatchExtraction:
    item = {"posting_id": "p1", "is_relevant": True, "skills": ["SQL"], **salary}
    return BatchExtraction(items=[PostingExtraction(**item)])


def posting(description: str = DESCRIPTION, title: str = "Data Analyst") -> Posting:
    return Posting(id="p1", title=title, description=description)


def verify(batch: BatchExtraction, description: str = DESCRIPTION) -> tuple[Any, list[str]]:
    verified = verify_extraction(batch, {"p1": posting(description)})
    return verified.batch.items[0], verified.warnings


@pytest.mark.parametrize(
    ("description", "quote", "expected"),
    [
        ("Pay: ₹8-12 LPA.", "₹8-12 LPA", (800_000, 1_200_000, "INR", "annual")),
        (
            "CTC 8 to 12 lakhs per annum.",
            "8 to 12 lakhs per annum",
            (800_000, 1_200_000, None, "annual"),
        ),
        (
            "Stipend INR 50,000/month for interns.",
            "INR 50,000/month",
            (50_000, 50_000, "INR", "monthly"),
        ),
        ("Fixed pay Rs. 6L with bonus.", "Rs. 6L", (600_000, 600_000, "INR", "annual")),
    ],
    ids=["rupee-LPA", "lakhs-per-annum", "INR-per-month", "Rs-6L"],
)
def test_verified_indian_salary_is_kept_with_python_figures(
    description: str, quote: str, expected: tuple[Any, ...]
) -> None:
    item, warnings = verify(extraction(salary_quote=quote), description)
    figures = (item.stated_salary_min, item.stated_salary_max)
    assert (*figures, item.stated_salary_currency, item.stated_salary_period) == expected
    assert item.salary_quote == quote
    assert warnings == []


def test_whitespace_differences_do_not_fail_a_real_quote() -> None:
    """The description has 'Compensation:   ₹8-12 LPA' with several spaces."""
    item, warnings = verify(extraction(salary_quote="Compensation: ₹8-12 LPA"))
    assert item.stated_salary_max == 1_200_000
    assert warnings == []


def test_fabricated_quote_is_dropped_with_a_warning_and_the_item_kept() -> None:
    batch = extraction(
        stated_salary_min=1_500_000,
        stated_salary_max=2_000_000,
        stated_salary_currency="INR",
        stated_salary_period="annual",
        salary_quote="₹15-20 LPA",
    )
    item, warnings = verify(batch)
    assert (item.stated_salary_min, item.stated_salary_max, item.salary_quote) == (None, None, None)
    assert (item.stated_salary_currency, item.stated_salary_period) == (None, None)
    assert (item.is_relevant, item.skills) == (True, ["SQL"])
    assert warnings == [
        "Dropped stated salary for posting p1: the quote '₹15-20 LPA' is not in the posting text."
    ]


def test_llm_figures_are_replaced_by_figures_read_from_the_quote() -> None:
    """Design rule 1: a real quote with wrong numbers keeps the quote's numbers, not the LLM's."""
    item, _ = verify(
        extraction(stated_salary_min=8, stated_salary_max=12, salary_quote="₹8-12 LPA")
    )
    assert (item.stated_salary_min, item.stated_salary_max) == (800_000, 1_200_000)


def test_figures_without_a_quote_are_dropped() -> None:
    item, warnings = verify(extraction(stated_salary_min=800_000, stated_salary_max=1_200_000))
    assert item.stated_salary_min is None
    assert "no quote of the posting text was given" in warnings[0]


def test_quote_without_amount_is_dropped() -> None:
    item, warnings = verify(extraction(salary_quote="plus benefits"))
    assert item.salary_quote is None
    assert "no pay amount could be read" in warnings[0]


def test_quote_without_period_is_dropped_unless_in_lakh() -> None:
    item, warnings = verify(extraction(salary_quote="₹50,000"), "Pay ₹50,000 fixed.")
    assert item.salary_quote is None
    assert "states no pay period" in warnings[0]


def test_unknown_posting_id_cannot_verify_its_quote() -> None:
    verified = verify_extraction(extraction(salary_quote="₹8-12 LPA"), {})
    assert verified.batch.items[0].salary_quote is None
    assert len(verified.warnings) == 1


def test_without_context_nothing_is_verified_or_dropped() -> None:
    """The LLM output parser has no descriptions; verification happens in verify_extraction."""
    item = extraction(salary_quote="₹15-20 LPA", stated_salary_min=1.0).items[0]
    assert (item.salary_quote, item.stated_salary_min) == ("₹15-20 LPA", 1.0)


def test_items_without_salary_produce_no_warnings() -> None:
    item, warnings = verify(extraction())
    assert (item.salary_quote, warnings) == (None, [])


def test_ad_tip_count_must_match_its_evidence() -> None:
    with pytest.raises(ValidationError, match="posting_count"):
        AdTip(key="tip.show_salary", text="x", posting_count=3, evidence_ids=["a", "b"])


@pytest.mark.parametrize("keys", [[], ["a", "b", "c", "d", "e"]])
def test_insight_draft_cites_one_to_four_metric_keys(keys: list[str]) -> None:
    with pytest.raises(ValidationError, match="metric_keys"):
        InsightDraft(dimension="demand", statement="x", metric_keys=keys)
