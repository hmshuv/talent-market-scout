"""Indian hiring terms read by code, and the PPO metric built on them.

Covers intern words (and words that only look like them), PPO phrases with the whole-word
check, removing PPO from a role, vague place answers, the intern title rule in extraction,
and the PPO metric end to end: evidence ids, its basis, its fact, its required statement,
intern searches only, and its UI tile.
"""

from __future__ import annotations

from typing import Any

import pytest

from scout.analysis.conversion import SNIPPET_ASSUMPTION, conversion_metrics
from scout.analysis.coverage import coverage
from scout.analysis.hiring_terms import (
    is_vague_place,
    mentions_conversion,
    names_intern_level,
    without_conversion_terms,
)
from scout.analysis.relevance import relevant_ids
from scout.analysis.salary import pay_metrics
from scout.brief.ad_tips import display_title
from scout.brief.facts import CONVERSION_KEY, build_facts
from scout.brief.required import required_facts, required_problems
from scout.nodes.compute_metrics import build_metrics
from scout.nodes.fetch import market_context
from scout.schemas import (
    BatchExtraction,
    HiringRequest,
    InsightDraft,
    Posting,
    PostingExtraction,
    SearchPlan,
    verify_extraction,
)
from scout.state import ScoutState
from scout.ui import view
from tests.brief_fixture import fixture_state


@pytest.mark.parametrize(
    ("text", "intern"),
    [
        ("AI Engineer remote intern + PPO", True), ("Summer Internship - ML", True),
        ("fresher java developer pune", True), ("Graduate Trainee", True),
        ("0-1 years experience", True), ("0 to 1 yrs", True), ("0\u20131 years", True),
        ("10-1 years", False), ("Internal Auditor", False), ("International Sales", False),
    ],
)  # fmt: skip
def test_intern_level_words(text: str, intern: bool) -> None:
    assert names_intern_level(text) is intern


@pytest.mark.parametrize(
    ("text", "mentions"),
    [
        ("PPO based on performance", True), ("pre placement offers available", True),
        ("Preplacement offer", True), ("Full time conversion for top interns", True),
        ("opportunity to grow", False), ("HAPPO Labs", False), ("ppol", False),
    ],
)  # fmt: skip
def test_ppo_phrases_are_whole_words(text: str, mentions: bool) -> None:
    assert mentions_conversion(text) is mentions


@pytest.mark.parametrize(
    ("role", "searched"),
    [
        ("AI Engineer + PPO", "AI Engineer"), ("AI Engineer (PPO)", "AI Engineer"),
        ("AI Engineer with pre-placement offer", "AI Engineer"), ("R&D Engineer", "R&D Engineer"),
    ],
)  # fmt: skip
def test_ppo_leaves_the_role(role: str, searched: str) -> None:
    assert without_conversion_terms(role) == searched


@pytest.mark.parametrize(
    ("answer", "vague"),
    [
        ("anywhere", True), ("anywhere from India", True), ("Doesn't matter", True),
        ("any", True), ("no preference", True), ("India", False), ("Bangalore", False),
        ("remote", False),
    ],
)  # fmt: skip
def test_vague_place_answers(answer: str, vague: bool) -> None:
    assert is_vague_place(answer) is vague


def test_an_intern_title_fixes_the_extracted_level() -> None:
    postings = {"p1": Posting(id="p1", title="Data Analyst Intern")}
    batch = BatchExtraction(
        items=[PostingExtraction(posting_id="p1", is_relevant=True, seniority="mid")]
    )
    assert verify_extraction(batch, postings).batch.items[0].seniority == "intern"


# ---------------------------------------------------------------------------
# The PPO metric
# ---------------------------------------------------------------------------
def postings_with(mentions: int, total: int, full_text: bool = False) -> dict[str, Posting]:
    return {
        f"p{i}": Posting(
            id=f"p{i}",
            title="AI Engineer Intern",
            description="Stipend 25k. PPO for top performers." if i < mentions else "Stipend 25k.",
            full_text=full_text,
        )
        for i in range(total)
    }


def extracted(postings: dict[str, Posting]) -> dict[str, PostingExtraction]:
    return {pid: PostingExtraction(posting_id=pid, is_relevant=True) for pid in postings}


def test_ppo_mentions_cite_the_postings_that_say_so() -> None:
    postings = postings_with(mentions=3, total=12)
    metric = conversion_metrics(extracted(postings), postings)
    assert (metric.mentions.count, metric.analysed_count, metric.basis) == (3, 12, "all")
    assert metric.mentions.evidence_ids == ["p0", "p1", "p2"]


def test_ppo_mentions_are_counted_over_full_text_when_there_are_twenty() -> None:
    snippets = {f"s{i}": Posting(id=f"s{i}", title="AI Intern") for i in range(30)}
    postings = {**postings_with(mentions=5, total=20, full_text=True), **snippets}
    metric = conversion_metrics(extracted(postings), postings)
    assert (metric.basis, metric.analysed_count, metric.mentions.count) == ("full_text", 20, 5)


def intern_state(mentions: int, total: int, seniority: str = "intern") -> ScoutState:
    postings = postings_with(mentions, total)
    return {
        "request": HiringRequest(raw_text="x", role="AI Engineer", seniority=seniority),  # type: ignore[arg-type]
        "postings": postings,
        "extractions": extracted(postings),
    }


def test_the_ppo_metric_is_computed_for_intern_searches_only() -> None:
    metrics, _ = build_metrics(intern_state(2, 10))
    assert metrics.conversion is not None
    assert SNIPPET_ASSUMPTION in metrics.assumptions
    other, _ = build_metrics(intern_state(2, 10, seniority="any"))
    assert other.conversion is None


def test_the_ppo_fact_and_its_requirement() -> None:
    metrics, _ = build_metrics(intern_state(3, 12))
    facts = build_facts(metrics)
    fact = facts[CONVERSION_KEY]
    assert fact.text == "3 of 12 postings (25%) mention a PPO or full-time conversion"
    assert fact.evidence_ids == ["p0", "p1", "p2"]
    assert fact.complement == "9 of 12 postings (75%)"
    (required,) = [r for r in required_facts(facts, metrics) if r.group == "conversion"]
    missing = required_problems([], [required])
    assert missing[0].startswith("Insights must state how many postings mention a PPO")
    stated = InsightDraft(
        dimension="demand",
        statement="3 of 12 intern postings (25%) mention a PPO.",
        metric_keys=[CONVERSION_KEY],
    )
    assert required_problems([stated], [required]) == []


def test_no_ppo_fact_below_the_floor_of_five_postings() -> None:
    metrics, _ = build_metrics(intern_state(1, 4))
    assert CONVERSION_KEY not in build_facts(metrics)


def test_an_intern_brief_shows_a_ppo_tile() -> None:
    from tests.test_render import fixed_brief

    base = fixture_state()["metrics"]
    assert len(view.tiles(fixed_brief(), base)) == 4, "no PPO tile outside intern searches"
    metrics, _ = build_metrics(intern_state(3, 12))
    with_ppo: Any = base.model_copy(update={"conversion": metrics.conversion})
    tile = view.tiles(fixed_brief(), with_ppo)[-1]
    assert (tile.label, tile.value, tile.caption) == ("Mention a PPO", "25%", "3 of 12 postings")


# ---------------------------------------------------------------------------
# Defects found by the first live intern run ("AI Engineer remote intern + PPO", India)
# ---------------------------------------------------------------------------
INTERN_VARIANTS = ["ai engineer intern", "machine learning intern"]


def test_intern_titles_count_as_relevant_in_an_intern_search() -> None:
    titles = ["AI/ML Intern", "Artificial Intelligence intern Fresher", "Marketing Manager"]
    postings = [Posting(id=f"p{i}", title=title) for i, title in enumerate(titles)]
    assert relevant_ids(postings, INTERN_VARIANTS) == ["p0", "p1"]
    marketing = [Posting(id="m", title="Marketing Intern")]
    assert relevant_ids(marketing, ["data analyst"]) == [], "only an intern search widens"


def test_an_adzuna_total_below_the_postings_found_is_not_the_market_size() -> None:
    plan = SearchPlan.model_validate(
        {"title_variants": INTERN_VARIANTS, "location": "India", "country_code": "in",
         "location_scope": "country", "remote": True, "rationale": "r"}
    )  # fmt: skip
    found, notes = market_context(plan, {"ai engineer intern": 0}, in_hand=29)
    assert found == {}
    assert notes == [
        "Adzuna's total (0) is below the 29 relevant postings found, so it was not used as "
        "the market size."
    ]
    found, notes = market_context(plan, {"ai engineer intern": 211}, in_hand=29)
    assert (found["market_size"], notes) == (211, [])


STIPEND_TEXT = "Stipend:\nINR₹ 15,000 /month\n\nDeadline: 30 Dec"


@pytest.mark.parametrize(
    ("quote", "kept"),
    [
        ("INR\u2009\u200915,000 /month", True),  # the rupee sign dropped, thin spaces left
        ("INR\u20b9 15,000 /month", True),  # copied exactly
        ("INR 16,000 /month", False),  # a different amount still fails
    ],
)
def test_a_stipend_quote_may_drop_its_currency_sign(quote: str, kept: bool) -> None:
    postings = {"p1": Posting(id="p1", title="AI Intern", description=STIPEND_TEXT)}
    item = PostingExtraction(
        posting_id="p1", is_relevant=True, stated_salary_min=15000, salary_quote=quote
    )
    result = verify_extraction(BatchExtraction(items=[item]), postings).batch.items[0]
    stated = (result.stated_salary_min, result.stated_salary_currency, result.stated_salary_period)
    assert stated == ((15000.0, "INR", "monthly") if kept else (None, None, None))


def test_intern_stipends_pass_the_sanity_floor_only_in_an_intern_search() -> None:
    postings = {"p1": Posting(id="p1", title="AI Intern")}
    stipend = {
        "p1": PostingExtraction(
            posting_id="p1", is_relevant=True, stated_salary_min=5000,
            stated_salary_currency="INR", stated_salary_period="monthly",
        )
    }  # fmt: skip
    assert pay_metrics(postings, stipend, "INR", intern=True).metrics.sample_size == 1
    assert pay_metrics(postings, stipend, "INR").metrics.outlier_ids == ["p1"]


def test_the_pay_gap_says_usable_not_stated() -> None:
    gap = coverage("pay", 0, 29).gap_note
    assert gap == "no usable stated salary in 100% of postings (29 of 29); too few to report"


@pytest.mark.parametrize(
    ("title", "shown"),
    [
        ("ai engineer intern", "AI Engineer Intern"),
        ("machine learning intern", "Machine Learning Intern"),
        ("Ai Engineer Intern", "AI Engineer Intern"),
        ("iOS Developer", "iOS Developer"),
    ],
)
def test_a_lower_case_variant_is_shown_in_title_case(title: str, shown: str) -> None:
    assert display_title(title, "AI Engineer") == shown
