"""The brief layer: money formatting, number grounding, the fact sheet, ad tips and the
draft checks. Built on the synthetic Bangalore postings (tests/brief_fixture.py)."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from scout.brief.ad_tips import ad_tips
from scout.brief.assemble import insight_from
from scout.brief.facts import build_facts, lead_skill_options, outlook_lines
from scout.brief.grounding import allowed_values, ungrounded_figures
from scout.brief.money import format_money, indian_grouping, score_text, short_money
from scout.brief.required import names_in, required_problems
from scout.brief.validate import DraftRules, allowed_titles, draft_problems
from scout.nodes.compute_metrics import build_metrics
from scout.schemas import AdTipDraft, BriefDraft, InsightDraft, Posting, PostingExtraction
from tests.brief_fixture import QUERY, fixture_state, rules_for


# ---------------------------------------------------------------------------
# Money
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("amount", "currency", "shown"),
    [
        (850_000, "INR", "₹8.5 LPA (₹8,50,000)"),
        (1_200_000, "INR", "₹12 LPA (₹12,00,000)"),
        (12_500_000, "INR", "₹125 LPA (₹1,25,00,000)"),
        (85_000, "USD", "$85,000"),
        (45_250.4, "GBP", "£45,250"),
    ],
)
def test_format_money(amount: float, currency: str, shown: str) -> None:
    assert format_money(amount, currency) == shown


@pytest.mark.parametrize(
    ("annual", "currency", "shown"),
    [
        (180_000, "INR", "₹15,000/month"),
        (1_440_000, "INR", "₹1,20,000/month"),
        (15_000, "USD", "$1,250/month"),
    ],
)
def test_intern_pay_is_shown_per_month(annual: float, currency: str, shown: str) -> None:
    """Stipends are quoted monthly; '₹1.8 LPA' would read as a salary."""
    assert format_money(annual, currency, "monthly") == shown
    assert short_money(annual, currency, "monthly") == shown


@pytest.mark.parametrize(
    ("amount", "grouped"), [(999, "999"), (1_000, "1,000"), (100_000, "1,00,000")]
)
def test_indian_grouping(amount: int, grouped: str) -> None:
    assert indian_grouping(amount) == grouped


# ---------------------------------------------------------------------------
# Number grounding
# ---------------------------------------------------------------------------
FACT_TEXTS = [
    "median annual pay ₹14.5 LPA (₹14,50,000), from 7 stated salaries",
    "low end of the typical pay range ₹11 LPA (₹11,00,000), from 7 stated salaries",
    "posted in the last 14 days: 33 of 50 dated postings (66%)",
    "Python 3: in 4 of 12 postings that list skills (33%)",
    "median annual pay $85,000, from 40 stated salaries",
]


@pytest.mark.parametrize(
    "text",
    [
        "Median pay is ₹14.5 LPA across 7 salaries.",
        "Median pay is 14.5 lakh.",
        "Median pay is ₹14,50,000.",
        "Median pay is INR 1,450,000.",
        "The middle half earns ₹11-14.5 LPA.",
        "66% of 50 postings are fresh.",
        "In 4 of 12 postings that list skills.",
        "US median pay is $85k.",
        "Python 3 and S3 appear.",  # '3' is on the sheet; 'S3' is a name, not a figure
        "A median posting age of 9.4 days.",  # 9 is not on the sheet: see below
    ][:-1],
)
def test_grounding_accepts_rupee_lakh_percent_and_k_variants(text: str) -> None:
    assert ungrounded_figures(text, allowed_values(FACT_TEXTS)) == []


@pytest.mark.parametrize(
    ("text", "invented"),
    [
        ("Median pay is ₹15 LPA.", ["₹15 LPA"]),
        ("Median pay is ₹14.4 LPA.", ["₹14.4 LPA"]),
        ("40% ask for SQL.", ["40%"]),
        ("17 postings are fresh.", ["17"]),
        ("Pay rose 12% this year.", ["12%"]),
    ],
)
def test_grounding_rejects_invented_figures(text: str, invented: list[str]) -> None:
    assert ungrounded_figures(text, allowed_values(FACT_TEXTS)) == invented


@pytest.mark.parametrize(
    "text", ["66 percent", "66 per cent", "66 Percent", "66\uff05", "66\\%", "66 %"]
)
def test_every_spelling_of_a_percentage_is_read_as_one(text: str) -> None:
    """A correct '64 percent' was rejected as a bare, invented 64 in a real Flash-Lite draft."""
    assert ungrounded_figures(f"{text} of postings are fresh.", allowed_values(FACT_TEXTS)) == []


@pytest.mark.parametrize(
    ("text", "invented"), [("40 percent", "40 percent"), ("13 percentile", "13")]
)
def test_a_percentage_word_still_needs_a_percentage_fact(text: str, invented: str) -> None:
    """'40 stated salaries' does not ground '40 percent'; 'percentile' is not a percent."""
    assert ungrounded_figures(f"{text} ask for SQL.", allowed_values(FACT_TEXTS)) == [invented]


# ---------------------------------------------------------------------------
# Fact sheet: show, but demote
# ---------------------------------------------------------------------------
def test_thin_pay_and_skills_are_shown_at_low_confidence_with_their_caveat() -> None:
    """7 salaries and 11 skill-listing postings of 50: over the floor, under 30% coverage."""
    facts = build_facts(fixture_state()["metrics"])
    median = facts["salary.median"]
    assert median.confidence.level == "Low"
    assert median.confidence.reason.endswith(
        "; based on only 7 salaries, so treat it as a rough guide; "
        "skewed toward senior roles (16 of 21 that state a level)"
    )
    sql = facts["skills.top[0]"]
    assert sql.text == "SQL: in 4 of 11 postings that list skills (36%)"
    assert (sql.confidence.level, sql.confidence.reason) == (
        "Low", "11 postings list skills, SQL in 4 of 11; based on only 11 ads that list "
        "skills, so treat it as a rough guide",
    )  # fmt: skip
    assert "skills.top[3]" not in facts, "Excel and Tableau are each named once: anecdotes"


def test_facts_below_the_floor_are_left_out_and_the_api_total_is_cited() -> None:
    state = fixture_state()
    facts = build_facts(state["metrics"])
    assert not any(key.startswith("demand.work_mode") for key in facts)
    assert "work mode not stated in 100% of postings (50 of 50); too few to report" in (
        state["metrics"].data_gaps
    )
    total = facts["demand.market_total"]
    assert (total.source, total.market_total, total.query) == ("api_count", 211, QUERY)
    assert total.text == "211 live ads listed on Adzuna; 50 analysed"
    assert facts["demand.dominant_seniority"].text == (
        "senior level: 16 of 21 postings that state a level (76%)"
    )


def test_every_fact_belongs_to_one_question_group() -> None:
    groups = {key: fact.group for key, fact in build_facts(fixture_state()["metrics"]).items()}
    assert groups["demand.unique_employers"] == groups["demand.top5_employer_share"] == "employers"
    assert groups["salary.median"] != groups["salary.disclosure"]


# ---------------------------------------------------------------------------
# Ad tips
# ---------------------------------------------------------------------------
def test_ad_tips_fire_on_their_thresholds_and_cite_their_figures() -> None:
    tips = ad_tips(fixture_state()["metrics"], "Data Analyst")
    assert [(tip.key, tip.posting_count) for tip in tips] == [
        ("tip.show_salary", 43), ("tip.state_work_mode", 50),
        ("tip.level_in_title", 16), ("tip.post_soon", 33),
    ]  # fmt: skip
    assert tips[0].text == (
        "Show the salary range in the ad: 86% of competing postings (43 of 50) don't, so a "
        "stated range stands out."
    )
    assert tips[2].text == (
        "Make the level explicit in the title (e.g. 'Senior Data Analyst' or 'Data Analyst II'); "
        "76% of postings that state a level are senior (16 of 21), so an ad without a level "
        "competes with them."
    )


def test_no_tips_when_the_market_already_does_it() -> None:
    state = fixture_state()
    for pid, extraction in state["extractions"].items():
        state["extractions"][pid] = extraction.model_copy(
            update={"work_mode": "hybrid", "seniority": "any"}
        )
    keys = [tip.key for tip in ad_tips(build_metrics(state)[0], "Data Analyst")]
    assert keys == ["tip.show_salary", "tip.post_soon"]


# ---------------------------------------------------------------------------
# Draft checks
# ---------------------------------------------------------------------------
GOOD = (
    (["demand.market_total"], "211 ads listed on Adzuna; 50 analysed."),
    (["demand.posted_last_14_days"], "33 of 50 dated postings (66%) went up in the last 14 days."),
    (["demand.top_employers[0]", "demand.top5_employer_share"],
     "The top hiring employers are Lumen (3), Marketlens, Northgate, Orbit and TalentHive "
     "(2 each); the top 5 hold only 11 of 50 postings (22%)."),
    (["salary.median", "salary.range"],
     "Median stated pay is ₹14.5 LPA and the typical pay range (middle half of salaries) is "
     "₹11 LPA to ₹15.5 LPA, based on only 7 salaries, so treat it as a rough guide."),
    (["salary.disclosure"], "Only 7 of 50 postings (14%) state a salary."),
    (["skills.top[0]"], "SQL (4), Power BI (3) and Python (2) lead 11 skill-listing postings."),
)  # fmt: skip
"""A draft that states every required fact of the fixture run."""


def without_required() -> DraftRules:
    """The fixture's rules minus the coverage rule, for tests of one other rule at a time."""
    return replace(rules_for(fixture_state()), required=())


def draft(*insights: tuple[list[str], str], **fields: Any) -> BriefDraft:
    tips = [
        AdTipDraft(tip_key=t.key, text=t.text) for t in rules_for(fixture_state()).tips.values()
    ]
    data: dict[str, Any] = {
        "summary": "211 ads are listed on Adzuna and 50 were analysed. Pay data is thin. "
        "Show the salary in the ad.",
        "insights": [
            InsightDraft(dimension="demand", statement=s, metric_keys=k) for k, s in insights
        ],
        "suggested_title": "Data Analyst",
        "lead_skills": ["SQL"],
        "outlook_reason": "33 of 50 dated postings went up in the last 14 days.",
        "ad_tips": tips,
    }
    return BriefDraft(**(data | fields))


def test_a_grounded_draft_has_no_problems() -> None:
    assert draft_problems(draft(*GOOD), rules_for(fixture_state())) == []


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"summary": "211 ads are listed. Pay is ₹18 LPA."}, "summary uses figures that are not"),
        ({"summary": "211 ads are listed."}, "summary has 1 sentences"),
        ({"summary": "211 ads are listed. The outlook score is high."}, "summary mentions the"),
        ({"outlook_reason": "A small set of 50 postings makes hiring harder."}, "Sample size"),
        ({"outlook_reason": "Pay rose 12%."}, "outlook_reason uses figures"),
        ({"lead_skills": ["SQL", "Kubernetes"]}, "lead_skills ['Kubernetes'] are not in LEAD"),
        ({"suggested_title": "Data Scientist"}, "suggested_title must be one of: data analyst"),
        ({"ad_tips": []}, "ad_tips must reword each AD TIPS entry once"),
    ],
)
def test_draft_checks_name_each_problem(change: dict[str, Any], problem: str) -> None:
    problems = draft_problems(draft(*GOOD, **change), rules_for(fixture_state()))
    assert len(problems) == 1, problems
    assert problems[0].startswith(problem)


def test_the_model_cannot_add_a_tip_or_invent_its_figure() -> None:
    extra = [*draft(*GOOD).ad_tips, AdTipDraft(tip_key="tip.hire_fast", text="Hire in 97 days.")]
    problems = draft_problems(draft(*GOOD, ad_tips=extra), rules_for(fixture_state()))
    assert problems[0] == "ad_tips ['tip.hire_fast'] are not in AD TIPS; do not add tips."
    assert "ad tip tip.hire_fast uses figures that are not in the metrics: '97'" in problems[1]


def test_two_insights_on_one_question_are_rejected() -> None:
    """Employer count and employer concentration answer one question: combine them."""
    bad = draft(
        (["demand.market_total"], "211 ads listed on Adzuna; 50 analysed."),
        (["demand.unique_employers"], "44 distinct employers across 50 postings."),
        (["demand.top5_employer_share"], "The top 5 employers hold 11 of 50 postings (22%)."),
    )
    assert draft_problems(bad, without_required()) == [
        "Insights 2 and 3 all use 'employers' metrics; combine them into one insight that lists "
        "every key it uses in metric_keys."
    ]


def test_insight_checks_unknown_keys_mixed_groups_invented_and_missing_figures() -> None:
    bad = draft(
        (["salary.p90"], "Pay is 99 LPA at the top."),
        (["demand.market_total", "salary.disclosure"], "211 ads; 7 state pay."),
        (["demand.relevant_count"], "Demand is strong."),
    )
    assert draft_problems(bad, without_required()) == [
        "Insight 1: metric_keys ['salary.p90'] do not exist.",
        "Insight 1 uses figures that are not in the metrics: '99 LPA'. Use only metric values.",
        "Insight 2 mixes metric groups ['pay_disclosure', 'volume']; use keys from one group.",
        "Insight 3 names no figure; state its number and posting count.",
    ]


def test_a_combined_insight_carries_both_evidence_sets_and_the_weaker_confidence() -> None:
    facts = build_facts(fixture_state()["metrics"])
    combined = insight_from(
        [facts["salary.median"], facts["salary.range"]], "Median pay is directional."
    )
    assert (combined.confidence, combined.posting_count) == ("Low", 7)
    mixed = insight_from([facts["demand.market_total"], facts["demand.relevant_count"]], "x 1")
    assert (mixed.source, mixed.market_total, mixed.posting_count) == ("api_count", 211, 50)


def test_allowed_titles_add_the_most_common_posting_title() -> None:
    titles = ["Data Analyst", "MIS Analyst", "MIS Analyst", "Data Analyst", "BI Analyst"]
    postings = {str(i): Posting(id=str(i), title=title) for i, title in enumerate(titles)}
    expected = ("data analyst", "Data Analyst", "MIS Analyst")  # tied most common: both
    assert allowed_titles(["data analyst"], postings) == expected


@pytest.mark.parametrize(("score", "shown"), [(0.595, "0.59"), (0.6, "0.60"), (0.3999, "0.39")])
def test_score_is_truncated_so_it_never_crosses_a_cutoff(score: float, shown: str) -> None:
    assert score_text(score) == shown


def test_skill_facts_are_phrased_over_postings_that_list_skills() -> None:
    state = fixture_state()
    for i, pid in enumerate(list(state["extractions"])[:20]):
        state["extractions"][pid] = PostingExtraction(
            posting_id=pid, is_relevant=True, skills=["SQL" if i < 16 else "Excel"]
        )
    for pid in list(state["extractions"])[20:]:
        state["extractions"][pid] = PostingExtraction(posting_id=pid, is_relevant=True)
    facts = build_facts(build_metrics(state)[0])
    assert facts["skills.top[0]"].text == "SQL: in 16 of 20 postings that list skills (80%)"
    assert facts["skills.listing_count"].text == "20 of 50 postings list skills"


def test_thin_pay_and_skill_facts_are_marked_directional_and_others_are_not() -> None:
    facts = rules_for(fixture_state()).facts
    directional = {key for key, fact in facts.items() if fact.directional}
    assert {"salary.median", "salary.range", "skills.top[0]"} <= directional
    assert not {"demand.market_total", "salary.disclosure"} & directional
    assert facts["salary.median"].confidence.reason.count("rough guide") == 1


SUMMARY = "211 ads are listed on Adzuna and 50 were analysed. {finding}. Show the salary."


def test_share_facts_carry_their_complement_computed_in_python() -> None:
    facts = build_facts(fixture_state()["metrics"])
    assert facts["demand.posted_last_14_days"].complement == "17 of 50 dated postings (34%)"
    assert facts["salary.disclosure"].complement == "43 of 50 postings (86%)"
    assert facts["demand.dominant_seniority"].complement == (
        "5 of 21 postings that state a level (24%)"
    )
    assert facts["demand.posted_last_30_days"].complement is None, "nothing is left out"
    assert facts["demand.top_employers[0]"].complement is None, "not a meaningful 'not'"
    assert facts["skills.top[0]"].complement is None


@pytest.mark.parametrize(
    "finding",
    [
        "34% of postings are older than 14 days (17 of 50)",
        "86% of postings (43 of 50) do not state a salary",
        "outside the top 5 employers sit 39 of 50 postings (78%)",
    ],
)
def test_a_correct_complement_is_grounded(finding: str) -> None:
    summary = SUMMARY.format(finding=finding)
    assert draft_problems(draft(*GOOD, summary=summary), rules_for(fixture_state())) == []


def test_a_wrong_complement_is_still_rejected() -> None:
    summary = SUMMARY.format(finding="35% of postings are older than 14 days (18 of 50)")
    problems = draft_problems(draft(*GOOD, summary=summary), rules_for(fixture_state()))
    assert problems == [
        "summary uses figures that are not in the metrics: '35%', '18'. Use only metric values."
    ]


def test_a_directional_figure_in_the_summary_must_carry_its_caveat() -> None:
    """A real draft wrote 'Median pay is around ₹14.5 LPA' with no hint it rests on 7 ads."""
    rules = rules_for(fixture_state())
    bare = SUMMARY.format(finding="Median pay is ₹14.5 LPA")
    problems = draft_problems(draft(*GOOD, summary=bare), rules)
    assert problems == [
        "summary quotes ['₹14.5 LPA'], which come from too few postings; say so in the same "
        "sentence, e.g. 'based on only 7 salaries, so treat it as a rough guide'."
    ]
    caveated = SUMMARY.format(
        finding="Median pay is ₹14.5 LPA, based on only 7 salaries, so treat it as a rough guide"
    )
    assert draft_problems(draft(*GOOD, summary=caveated), rules) == []


@pytest.mark.parametrize("label", ["Low confidence", "medium-confidence", "HIGH CONFIDENCE"])
def test_a_summary_naming_a_confidence_level_is_rejected(label: str) -> None:
    """Confidence is printed beside each figure; inside the summary it reads as jargon."""
    caveated = SUMMARY.format(finding=f"Median pay is ₹14.5 LPA ({label}, a rough guide)")
    problems = draft_problems(draft(*GOOD, summary=caveated), rules_for(fixture_state()))
    assert any("summary names a confidence level" in p for p in problems)


def test_lead_skills_are_common_skills_and_at_most_five() -> None:
    """SQL 36%, Power BI 27%, Python 18% of skill-listing postings lead; Excel (1) cannot."""
    state = fixture_state()
    rules = rules_for(state)
    assert rules.lead_skills == ("SQL", "Power BI", "Python")
    problems = draft_problems(draft(*GOOD, lead_skills=["SQL", "Excel"]), rules)
    assert any("lead_skills ['Excel'] are not in LEAD SKILLS" in p for p in problems)
    six = replace(rules, lead_skills=("SQL", "Power BI", "Python", "A", "B", "C"))
    problems = draft_problems(draft(*GOOD, lead_skills=list(six.lead_skills)), six)
    assert any("choose at most 5" in p for p in problems)


def test_a_skill_under_15_percent_of_skill_listing_postings_cannot_lead() -> None:
    """Python is in 2 of 11 (18%); with 3 more listing postings it is 2 of 14 (14%)."""
    metrics = fixture_state()["metrics"]
    top = metrics.skills.top_skills
    diluted = [item.model_copy(update={"share": item.count / 14}) for item in top]
    skills = metrics.skills.model_copy(update={"top_skills": diluted, "with_skills_count": 14})
    assert [i.label for i in lead_skill_options(skills)] == ["SQL", "Power BI"]


def test_firm_figures_in_the_summary_need_no_caveat() -> None:
    """50 is also a firm figure (postings analysed), so quoting it is never flagged."""
    firm = SUMMARY.format(finding="Only 7 of 50 postings (14%) state a salary")
    assert draft_problems(draft(*GOOD, summary=firm), rules_for(fixture_state())) == []


def test_outlook_lines_say_which_way_each_signal_pushes_and_hide_the_score() -> None:
    lines = outlook_lines(fixture_state()["metrics"])
    assert lines[0] == "Label (decided by code): Competitive."
    assert (
        "- employer_spread (makes hiring harder): the top 5 employers hold 22% of postings: "
        "demand is spread over many firms, each competing with many rivals."
    ) in lines
    assert (
        "- market_size (neutral): 211 ads listed on Adzuna: a mid-sized market, "
        "neither rare nor common."
    ) in lines
    assert "- pay_spread: Not scored: 7 stated salaries (needs 10)." in lines
    assert not any("score " in line or "0.59" in line for line in lines)


@pytest.mark.parametrize("field", ["summary", "outlook_reason"])
@pytest.mark.parametrize("quote", ["with a score of 0.59", "scoring 0.59 of 1"])
def test_a_summary_or_reason_quoting_the_score_is_rejected(field: str, quote: str) -> None:
    rules = rules_for(fixture_state())
    assert rules.score == "0.59"
    change = {field: f"The market is Competitive, {quote}. It is busy. Post soon."}
    problems = draft_problems(draft(*GOOD, **change), rules)
    assert any(p.startswith(f"{field} mentions the outlook score") for p in problems)


# ---------------------------------------------------------------------------
# Required coverage
# ---------------------------------------------------------------------------
def test_the_fixture_requires_the_assignments_facts() -> None:
    required = rules_for(fixture_state()).required
    assert [r.what for r in required] == [
        "how many job ads were analysed",
        "how recent the postings are",
        "the top hiring employers with their counts",
        "the median pay",
        "the typical pay range",
        "the pay disclosure share",
        "the most requested skills",
    ]
    employers = required[2]
    assert employers.hint == (
        "Lumen Analytics Labs (3), Marketlens Research (2), Northgate Systems (2), "
        "Orbit Digital (2), TalentHive (2)"
    )


def test_a_draft_without_the_employers_insight_is_rejected() -> None:
    """A real draft dropped the employers; the summary naming them does not count."""
    insights = [i for i in GOOD if "demand.top_employers[0]" not in i[0]]
    summary = (
        "Lumen (3) and Marketlens Research (2) hire most. 50 postings were analysed. Show pay."
    )
    problems = draft_problems(draft(*insights, summary=summary), rules_for(fixture_state()))
    assert problems == [
        "Insights must state the top hiring employers with their counts (Lumen Analytics Labs "
        "(3), Marketlens Research (2), Northgate Systems (2), Orbit Digital (2), TalentHive "
        "(2)): add an insight citing demand.top_employers[0] in metric_keys; required facts "
        "come before optional ones."
    ]


def test_an_employers_insight_must_name_each_employer_and_count() -> None:
    insights = list(GOOD)
    insights[2] = (["demand.top_employers[0]"], "Lumen (3) and Marketlens Research (2) hire most.")
    problems = draft_problems(draft(*insights), rules_for(fixture_state()))
    assert problems == [
        "Insight 3 cites the top hiring employers with their counts but leaves out "
        "['Northgate Systems', 'Orbit Digital', 'TalentHive']; state Lumen Analytics Labs (3), "
        "Marketlens Research (2), Northgate Systems (2), Orbit Digital (2), TalentHive (2)."
    ]


def test_the_typical_pay_range_needs_both_ends() -> None:
    insights = list(GOOD)
    insights[3] = (["salary.median", "salary.range"], "Median pay is ₹14.5 LPA, up to ₹15.5 LPA.")
    problems = draft_problems(draft(*insights), rules_for(fixture_state()))
    assert problems == [
        "Insight 4 cites the typical pay range but leaves out ['₹11 LPA']; "
        "state ₹11 LPA to ₹15.5 LPA."
    ]


@pytest.mark.parametrize(
    ("name", "statement", "named"),
    [
        ("Lumen Analytics Labs", "Lumen (3) leads.", True),
        ("Asha\u2019s Online Academy", "Asha's Online Academy (2).", True),
        ("Orbit Digital", "OrbitX posted 2.", False),
        ("Northgate Systems", "Northgates posted 2.", False),
    ],
)
def test_an_employer_is_named_by_its_first_word(name: str, statement: str, named: bool) -> None:
    assert names_in(statement, name) is named


def test_each_requirement_is_met_by_its_own_template_sentence() -> None:
    """The template brief words required facts with these sentences, so it always passes."""
    for requirement in rules_for(fixture_state()).required:
        insight = InsightDraft(
            dimension="demand", statement=requirement.statement, metric_keys=[requirement.keys[0]]
        )
        assert required_problems([insight], [requirement]) == [], requirement.what


def test_an_intern_search_states_its_pay_facts_as_a_monthly_stipend() -> None:
    state = fixture_state()
    state["request"] = state["request"].model_copy(update={"seniority": "intern"})
    metrics = build_metrics(state)[0]
    assert metrics.pay.period == "monthly"
    assert metrics.pay.median is not None, "values stay annual; only the display changes"
    median = build_facts(metrics)["salary.median"].text
    assert median.startswith("median monthly stipend ₹")
    assert "/month" in median
    assert "LPA" not in median


@pytest.mark.parametrize(
    ("reason", "rejected"),
    [
        # Groq's correct draft on Data Analyst, Bangalore (13 Dec 2026), rejected before the fix.
        (
            "Hiring is competitive because many new ads (64% posted in the last 14 days) "
            "increase competition and the top 5 employers hold only 19% of postings.",
            False,
        ),
        ("Demand is spread out: the top 5 employers hold just a fifth of ads.", False),
        ("Hiring is hard because there are only 12 postings for this role.", True),
        ("A small pool of ads makes this role hard to fill.", True),
    ],
)
def test_a_share_of_postings_is_not_a_sample_size_excuse(reason: str, rejected: bool) -> None:
    problems = draft_problems(draft(*GOOD, outlook_reason=reason), rules_for(fixture_state()))
    assert any("Sample size" in p for p in problems) is rejected
