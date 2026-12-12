"""The write_brief node and its prompt: assembly from facts, retry with the error text,
the fallback note, and the template brief when both models fail."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from langchain_core.messages import BaseMessage

from scout.brief.assemble import BriefContext, template_brief
from scout.brief.facts import Fact, build_facts, outlook_lines
from scout.brief.grounding import ungrounded_figures
from scout.nodes.write_brief import run_notes, write_brief
from scout.prompts.write_brief import SYSTEM_PROMPT, build_write_brief_messages
from tests.brief_fixture import fixture_state, rules_for
from tests.fakes import InstallModels, draft_from_prompt

QUALITY = "anthropic:quality-model"


def test_write_brief_assembles_evidence_and_confidence_from_the_facts(
    install_models: InstallModels,
) -> None:
    install_models([draft_from_prompt])
    state = fixture_state()
    update = write_brief(state)
    brief = update["brief"]
    assert update["models_used"] == [QUALITY]
    facts = build_facts(state["metrics"])
    first_per_group: dict[str, Fact] = {}
    for fact in facts.values():
        first_per_group.setdefault(fact.group, fact)
    for insight, fact in zip(brief.insights, list(first_per_group.values())[:3], strict=True):
        assert insight.evidence_ids == fact.evidence_ids
        assert insight.confidence == fact.confidence.level
    assert brief.run_notes.warnings == ["An earlier warning."]
    assert brief.run_notes.models_used == ["anthropic:fast-model", QUALITY]


def test_thin_pay_gives_a_low_confidence_band_with_its_caveat(
    install_models: InstallModels,
) -> None:
    def with_skills(messages: list[BaseMessage]) -> dict[str, Any]:
        return draft_from_prompt(messages) | {"lead_skills": ["sql", "Power BI"]}

    install_models([with_skills])
    recs = write_brief(fixture_state())["brief"].recommendations
    band = recs.salary_band
    assert band is not None
    assert (band.sample_size, band.confidence) == (7, "Low")
    assert band.confidence_reason.endswith("directional: based on 7 of 50 postings")
    assert recs.lead_skills == ["SQL", "Power BI"], "the computed label's spelling"
    assert recs.lead_skills_confidence == "Low"
    assert recs.lead_skills_reason.endswith("directional: based on 11 of 50 postings")
    assert [tip.key for tip in recs.ad_tips] == [
        "tip.show_salary", "tip.state_work_mode", "tip.level_in_title", "tip.post_soon",
    ]  # fmt: skip


def test_an_invented_figure_is_sent_back_and_corrected(install_models: InstallModels) -> None:
    def invented(messages: list[BaseMessage]) -> dict[str, Any]:
        return draft_from_prompt(messages) | {"summary": "Median pay is ₹18 LPA. Demand is high."}

    primary, _ = install_models([invented, draft_from_prompt])
    update = write_brief(fixture_state())
    retry_prompt = str(primary.prompts[1][-1].content)
    assert "summary uses figures that are not in the metrics: '₹18 LPA'" in retry_prompt
    assert "₹18" not in update["brief"].summary
    assert "warnings" not in update


def test_reworded_tips_keep_their_rule_and_evidence(install_models: InstallModels) -> None:
    def reworded(messages: list[BaseMessage]) -> dict[str, Any]:
        reply = draft_from_prompt(messages)
        reply["ad_tips"][0]["text"] = "List the pay: 86% of rival ads (43 of 50) leave it out."
        return reply

    install_models([reworded])
    tip = write_brief(fixture_state())["brief"].recommendations.ad_tips[0]
    assert (tip.key, tip.text, tip.posting_count) == (
        "tip.show_salary", "List the pay: 86% of rival ads (43 of 50) leave it out.", 43,
    )  # fmt: skip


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
    statements = [i.statement for i in brief.insights]
    assert statements[:4] == [
        "211 ads listed on Adzuna; 50 analysed.",
        "Posted in the last 14 days: 33 of 50 dated postings (66%).",
        "The top 5 employers hold 11 of 50 postings (22%).",
        "Senior level: 16 of 21 postings that state a level (76%).",
    ]
    assert statements[-1] == "SQL: in 4 of 11 postings that list skills (36%)."
    first, second, third = brief.summary.split(". ", 2)
    assert first == (
        "211 Data Analyst ads are listed on Adzuna in Bangalore, and 33 of the 50 analysed "
        "(66%) went up in the last 14 days"
    )
    assert second.startswith("Median stated pay is ₹")
    assert "Low confidence" in second
    assert "directional: based on 7 of 50 postings" in second
    assert third.startswith("Next step: show the salary range in the ad: 86%")
    assert "score" not in brief.summary.casefold()


def test_template_brief_passes_its_own_grounding() -> None:
    """The fallback quotes the fact sheet, tips and outlook, so it cannot invent a figure."""
    state = fixture_state()
    rules = rules_for(state)
    context = BriefContext(
        role="Data Analyst",
        location="Bangalore",
        generated_at=datetime(2026, 12, 1, tzinfo=UTC),
        metrics=state["metrics"],
        rules=rules,
        run_notes=run_notes(state, [], []),
    )
    brief = template_brief(context)
    texts = [brief.summary, brief.hiring_outlook.reason, *(i.statement for i in brief.insights)]
    assert [f for text in texts for f in ungrounded_figures(text, rules.allowed_numbers)] == []


def test_suggested_title_keeps_the_drafts_title_case(install_models: InstallModels) -> None:
    def title_case(messages: list[BaseMessage]) -> dict[str, Any]:
        return draft_from_prompt(messages) | {"suggested_title": "Data  Analyst"}

    install_models([title_case])
    brief = write_brief(fixture_state())["brief"]
    assert brief.recommendations.suggested_title == "Data Analyst"


def test_a_brief_from_the_fallback_model_says_so(install_models: InstallModels) -> None:
    install_models([ConnectionError("504")], [draft_from_prompt])
    update = write_brief(fixture_state())
    note = "The brief was worded by the fallback model (openai:fallback-model): the primary failed."
    assert update["warnings"] == [note]
    assert update["brief"].run_notes.warnings[-1] == note


def test_cache_hits_reach_the_run_notes(install_models: InstallModels) -> None:
    install_models([draft_from_prompt])
    state = fixture_state()
    state["extraction_cache_hits"] = 50
    assert write_brief(state)["brief"].run_notes.extraction_cache_hits == 50


# ---------------------------------------------------------------------------
# The prompt
# ---------------------------------------------------------------------------
def test_prompt_fixes_the_summary_shape_and_names_no_tool() -> None:
    """Naming a tool, even to forbid it, primed gpt-oss-120b to call a made-up one."""
    assert "1. Market size and pace" in SYSTEM_PROMPT
    assert "Never mention the outlook score" in SYSTEM_PROMPT
    assert "at most ONE per metric group" in SYSTEM_PROMPT
    assert "Reply with a single BriefDraft object" in SYSTEM_PROMPT
    assert "tool" not in SYSTEM_PROMPT.lower()
    assert "Example of an EXCELLENT insight" in SYSTEM_PROMPT
    assert "Example of a BAD insight" in SYSTEM_PROMPT


def test_prompt_contains_the_fact_sheet_and_tips_and_no_raw_postings() -> None:
    state = fixture_state()
    rules = rules_for(state)
    messages = build_write_brief_messages(
        state["request"], [], rules.facts, outlook_lines(state["metrics"]), [], [],
        ["data analyst"], list(rules.tips.values()),
    )  # fmt: skip
    prompt = str(messages[-1].content)
    for key, fact in rules.facts.items():
        assert f"- {key} [{fact.group}]: {fact.text} [" in prompt
    assert all(f"- {key}: {tip.text}" in prompt for key, tip in rules.tips.items())
    assert "8000000042" not in prompt, "no posting ids or raw postings reach the model"
