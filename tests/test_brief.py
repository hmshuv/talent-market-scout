"""The brief layer: money formatting, number grounding, draft checks, facts, the write_brief
node's retry and template fallback. Built on the real recorded Bangalore postings."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import BaseMessage

from scout.brief.assemble import BriefContext, template_brief
from scout.brief.facts import build_facts, outlook_lines
from scout.brief.grounding import allowed_values, ungrounded_figures
from scout.brief.money import format_money, indian_grouping, score_text
from scout.brief.validate import DraftRules, allowed_titles, draft_problems
from scout.nodes.compute_metrics import build_metrics
from scout.nodes.write_brief import run_notes, write_brief
from scout.schemas import (
    BriefDraft,
    HiringRequest,
    InsightDraft,
    Posting,
    PostingExtraction,
    SearchPlan,
)
from scout.state import ScoutState
from scout.tools.adzuna import parse_postings
from tests.fakes import InstallModels, draft_from_prompt

FIXTURE = Path(__file__).parents[1] / "fixtures" / "adzuna" / "aef7492f86fcec2d.json"
QUERY = 'Adzuna search: "data analyst" in Bangalore, India, last 30 days'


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
    ("amount", "grouped"), [(999, "999"), (1_000, "1,000"), (100_000, "1,00,000")]
)
def test_indian_grouping(amount: int, grouped: str) -> None:
    assert indian_grouping(amount) == grouped


# ---------------------------------------------------------------------------
# Number grounding
# ---------------------------------------------------------------------------
FACT_TEXTS = [
    "median annual pay ₹14.5 LPA (₹14,50,000), from 7 stated salaries",
    "lower quartile ₹11 LPA (₹11,00,000), from 7 stated salaries",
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


# ---------------------------------------------------------------------------
# Facts and draft checks on the real fixture
# ---------------------------------------------------------------------------
STATED_SALARY = {
    "stated_salary_min": 1_200_000, "stated_salary_max": 1_800_000,
    "stated_salary_currency": "INR", "stated_salary_period": "annual",
    "salary_quote": "₹12,00,000 - ₹18,00,000 a year",
}  # fmt: skip
"""What the extractor found in posting 8000000042 on the real run."""
LEVELS = ["senior"] * 16 + ["lead"] * 3 + ["mid"] * 2
"""The real run's seniority mix: 21 postings state a level, 29 do not."""


def fixture_state() -> ScoutState:
    """The real Bangalore postings with the real run's salary and seniority extractions."""
    record = json.loads(FIXTURE.read_text())
    postings, _ = parse_postings(record["response"]["results"], "data analyst")
    extractions = {}
    for i, p in enumerate(postings):
        fields: dict[str, Any] = {"seniority": LEVELS[i] if i < len(LEVELS) else "any"}
        if p.id == "8000000042":
            fields |= STATED_SALARY
        extractions[p.id] = PostingExtraction(posting_id=p.id, is_relevant=True, **fields)
    state: ScoutState = {
        "request": HiringRequest(
            raw_text="Data Analyst, Bangalore",
            role="Data Analyst",
            location="Bangalore",
            country_code="in",
            currency="INR",
        ),
        "plan": SearchPlan(
            title_variants=["data analyst"], location="Bangalore", country_code="in", rationale="r"
        ),
        "postings": {p.id: p for p in postings},
        "extractions": extractions,
        "relevant_count": len(postings),
        "raw_fetched_count": len(postings),
        "market_size": 211,
        "market_query": QUERY,
        "warnings": ["An earlier warning."],
        "models_used": ["anthropic:fast-model"],
    }
    state["metrics"] = build_metrics(state)[0]
    return state


def rules_for(state: ScoutState) -> DraftRules:
    facts = build_facts(state["metrics"])
    return DraftRules(
        facts=facts,
        allowed_numbers=allowed_values(f.text for f in facts.values()),
        titles=("data analyst",),
        skills=("SQL", "Power BI"),
    )


def draft(*statements: tuple[str, str], **fields: Any) -> BriefDraft:
    insights = [InsightDraft(dimension="demand", statement=s, metric_key=k) for k, s in statements]
    data: dict[str, Any] = {
        "summary": "211 ads are listed on Adzuna. 50 were analysed.",
        "insights": insights,
        "suggested_title": "Data Analyst",
        "lead_skills": [],
        "outlook_reason": "50 postings were analysed.",
    }
    return BriefDraft(**(data | fields))


GOOD = (
    ("demand.market_total", "211 ads listed on Adzuna; 50 analysed."),
    ("demand.relevant_count", "50 relevant postings were analysed."),
    ("salary.disclosure", "Only 7 of 50 postings (14%) state a salary."),
)


def test_fixture_facts_skip_data_gaps_and_cite_the_api_total() -> None:
    """Pay (7 of 50) and work mode (none stated) are under 30% coverage: no facts for them;
    seniority (21 of 50 state a level) is over it, and senior holds 76% of those."""
    facts = build_facts(fixture_state()["metrics"])
    assert not any(key.startswith(("salary.median", "demand.work_mode")) for key in facts)
    total = facts["demand.market_total"]
    assert (total.source, total.market_total, total.query) == ("api_count", 211, QUERY)
    assert total.text == "211 ads listed on Adzuna; 50 analysed"
    assert len(total.evidence_ids) == 50
    assert facts["salary.disclosure"].text == "7 of 50 postings (14%) state a salary"
    assert facts["demand.dominant_seniority"].text == (
        "senior level: 16 of 21 postings that state a level (76%)"
    )
    assert facts["demand.dominant_seniority"].confidence.level == "Medium"


def test_skill_facts_are_phrased_over_postings_that_list_skills() -> None:
    state = fixture_state()
    for pid in list(state["extractions"])[:16]:
        state["extractions"][pid] = PostingExtraction(
            posting_id=pid, is_relevant=True, skills=["SQL"]
        )
    for pid in list(state["extractions"])[16:20]:
        state["extractions"][pid] = PostingExtraction(
            posting_id=pid, is_relevant=True, skills=["Excel"]
        )
    facts = build_facts(build_metrics(state)[0])
    assert facts["skills.top[0]"].text == "SQL: in 16 of 20 postings that list skills (80%)"
    assert facts["skills.listing_count"].text == "20 of 50 postings list skills"


def test_a_grounded_draft_has_no_problems() -> None:
    assert draft_problems(draft(*GOOD), rules_for(fixture_state())) == []


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"summary": "211 ads are listed. Pay is ₹18 LPA."}, "summary uses figures that are not"),
        ({"summary": "211 ads are listed."}, "summary has 1 sentences"),
        ({"outlook_reason": "Pay rose 12%."}, "outlook_reason uses figures"),
        ({"lead_skills": ["SQL", "Kubernetes"]}, "lead_skills ['Kubernetes'] are not top skills"),
        ({"suggested_title": "Data Scientist"}, "suggested_title must be one of: data analyst"),
    ],
)
def test_draft_checks_name_each_problem(change: dict[str, Any], problem: str) -> None:
    problems = draft_problems(draft(*GOOD, **change), rules_for(fixture_state()))
    assert len(problems) == 1
    assert problems[0].startswith(problem)


def test_insight_checks_unknown_key_duplicate_key_invented_and_missing_figures() -> None:
    bad = draft(
        ("salary.median", "Median pay is 14.5 LPA."),  # a data gap: not on the sheet
        ("demand.relevant_count", "50 relevant postings."),
        ("demand.relevant_count", "Demand is strong."),
    )
    assert draft_problems(bad, rules_for(fixture_state())) == [
        "metric_key 'demand.relevant_count' is used twice; give each insight its own metric.",
        "Insight 1: metric_key 'salary.median' does not exist.",
        "Insight 1 uses figures that are not in the metrics: '14.5 LPA'. Use only metric values.",
        "Insight 3 names no figure; state its number and posting count.",
    ]


def test_allowed_titles_add_the_most_common_posting_title() -> None:
    titles = ["Data Analyst", "MIS Analyst", "MIS Analyst", "Data Analyst", "BI Analyst"]
    postings = {str(i): Posting(id=str(i), title=title) for i, title in enumerate(titles)}
    expected = ("data analyst", "Data Analyst", "MIS Analyst")  # tied most common: both
    assert allowed_titles(["data analyst"], postings) == expected


# ---------------------------------------------------------------------------
# The node: success, retry with the error text, template fallback
# ---------------------------------------------------------------------------
def invented_then_valid(messages: list[BaseMessage]) -> dict[str, Any]:
    reply = draft_from_prompt(messages)
    reply["summary"] = "Median pay is ₹18 LPA. Demand is high."
    return reply


def test_write_brief_assembles_evidence_and_confidence_from_the_facts(
    install_models: InstallModels,
) -> None:
    install_models([draft_from_prompt])
    state = fixture_state()
    update = write_brief(state)
    brief = update["brief"]
    assert update["models_used"] == ["anthropic:quality-model"]
    facts = build_facts(state["metrics"])
    for insight, key in zip(brief.insights, list(facts)[:3], strict=True):
        assert insight.evidence_ids == facts[key].evidence_ids
        assert insight.confidence == facts[key].confidence.level
    assert brief.recommendations.salary_band is None, "pay is a data gap"
    assert "pay not stated in 86% of postings (43 of 50)" in brief.run_notes.data_gaps
    assert brief.run_notes.warnings == ["An earlier warning."]
    assert brief.run_notes.models_used == ["anthropic:fast-model", "anthropic:quality-model"]


def test_an_invented_figure_is_sent_back_and_corrected(install_models: InstallModels) -> None:
    primary, _ = install_models([invented_then_valid, draft_from_prompt])
    update = write_brief(fixture_state())
    retry_prompt = str(primary.prompts[1][-1].content)
    assert "summary uses figures that are not in the metrics: '₹18 LPA'" in retry_prompt
    assert "₹18" not in update["brief"].summary
    assert "warnings" not in update


def test_both_models_failing_gives_a_template_brief_and_a_warning(
    install_models: InstallModels,
) -> None:
    install_models([ConnectionError("down")], [ConnectionError("down")])
    update = write_brief(fixture_state())
    brief = update["brief"]
    assert update["warnings"][0].startswith(
        "Brief built from templates because the brief writer failed (No valid BriefDraft"
    )
    assert brief.run_notes.warnings[-1] == update["warnings"][0]
    assert [i.statement for i in brief.insights] == [
        "211 ads listed on Adzuna; 50 analysed.",
        "Posted in the last 14 days: 33 of 50 dated postings (66%).",
        "The top 5 employers hold 11 of 50 postings (22%).",
        "Senior level: 16 of 21 postings that state a level (76%).",
        "7 of 50 postings (14%) state a salary.",
    ]
    assert brief.summary == (
        "50 relevant Data Analyst postings in Bangalore were analysed (211 ads listed on "
        f"Adzuna). The hiring outlook is {brief.hiring_outlook.label} "
        f"({score_text(brief.hiring_outlook.score or 0)} of 1)."
    )
    assert brief.hiring_outlook.reason.startswith("The strongest signal is freshness (66%)")


def test_template_brief_passes_its_own_grounding() -> None:
    """The fallback quotes the fact sheet and outlook verbatim, so it cannot invent a figure."""
    state = fixture_state()
    metrics = state["metrics"]
    rules = rules_for(state)
    context = BriefContext(
        role="Data Analyst",
        location="Bangalore",
        generated_at=datetime(2026, 12, 1, tzinfo=UTC),
        metrics=metrics,
        rules=rules,
        run_notes=run_notes(state, [], []),
    )
    brief = template_brief(context)
    allowed = allowed_values([*(f.text for f in rules.facts.values()), *outlook_lines(metrics)])
    texts = [brief.summary, brief.hiring_outlook.reason, *(i.statement for i in brief.insights)]
    assert [figure for text in texts for figure in ungrounded_figures(text, allowed)] == []


@pytest.mark.parametrize(("score", "shown"), [(0.595, "0.59"), (0.6, "0.60"), (0.3999, "0.39")])
def test_score_is_truncated_so_it_never_crosses_a_cutoff(score: float, shown: str) -> None:
    assert score_text(score) == shown


def test_suggested_title_keeps_the_drafts_title_case(install_models: InstallModels) -> None:
    def title_case(messages: list[BaseMessage]) -> dict[str, Any]:
        return draft_from_prompt(messages) | {"suggested_title": "Data  Analyst"}

    install_models([title_case])
    brief = write_brief(fixture_state())["brief"]
    assert brief.recommendations.suggested_title == "Data Analyst"


def test_prompt_names_the_only_tool_and_gives_both_examples() -> None:
    """gpt-oss-120b (the fallback) once called a made-up 'write_brief' tool on a real run."""
    from scout.prompts.write_brief import SYSTEM_PROMPT

    assert "one call to the BriefDraft tool, the only tool available" in SYSTEM_PROMPT
    assert "Example of an EXCELLENT insight" in SYSTEM_PROMPT
    assert "Example of a BAD insight" in SYSTEM_PROMPT


def test_prompt_contains_only_the_fact_sheet_figures() -> None:
    """The model's sole source of numbers: every fact line, nothing from raw postings."""
    from scout.prompts.write_brief import build_write_brief_messages

    state = fixture_state()
    facts = build_facts(state["metrics"])
    messages = build_write_brief_messages(
        state["request"], [], facts, outlook_lines(state["metrics"]), [], [], ["data analyst"]
    )
    prompt = str(messages[-1].content)
    assert all(f"- {key}: {fact.text} [" in prompt for key, fact in facts.items())
    assert "8000000042" not in prompt, "no posting ids or raw postings reach the model"


def test_a_brief_from_the_fallback_model_says_so(install_models: InstallModels) -> None:
    install_models([ConnectionError("504")], [draft_from_prompt])
    update = write_brief(fixture_state())
    note = "The brief was worded by the fallback model (openai:fallback-model): the primary failed."
    assert update["warnings"] == [note]
    assert update["brief"].run_notes.warnings[-1] == note
