"""The write_brief node and its prompt: assembly from facts, retry with the error text,
the fallback note, and the template brief when both models fail."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from langchain_core.messages import BaseMessage

from scout.brief.assemble import BriefContext, template_brief
from scout.brief.facts import build_facts, outlook_lines
from scout.brief.grounding import ungrounded_figures
from scout.brief.required import required_lines
from scout.nodes.compute_metrics import build_metrics
from scout.nodes.write_brief import run_notes, write_brief
from scout.prompts.write_brief import SYSTEM_PROMPT, build_write_brief_messages
from scout.schemas import Seniority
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
    volume = brief.insights[0]
    pay = next(i for i in brief.insights if "median" in i.statement.casefold())
    assert set(volume.evidence_ids) == set(facts["demand.relevant_count"].evidence_ids)
    assert (volume.confidence, volume.source, volume.market_total) == ("High", "api_count", 211)
    assert (pay.confidence, pay.posting_count) == ("Low", 7), "weakest confidence of its facts"
    assert brief.run_notes.warnings == ["An earlier warning."]
    assert brief.run_notes.technical.models_used == ["anthropic:fast-model", QUALITY]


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
    assert band.confidence_reason.endswith(
        "based on only 7 salaries, so treat it as a rough guide; "
        "skewed toward senior roles (16 of 21 that state a level)"
    )
    assert recs.lead_skills == ["SQL", "Power BI"], "the computed label's spelling"
    assert recs.lead_skills_confidence == "Low"
    assert recs.lead_skills_reason.endswith(
        "based on only 11 ads that list skills, so treat it as a rough guide"
    )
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
    assert "warnings" not in update, "a template brief is a technical note, not a client caveat"
    assert update["tech_notes"] == [
        "Brief built from templates because no model wrote a valid brief; figures are unaffected.",
        "Attempt: anthropic:quality-model: ConnectionError: down",
        "Attempt: openai:fallback-model: ConnectionError: down",
    ]
    assert brief.run_notes.technical.notes[-3:] == update["tech_notes"]
    statements = [i.statement for i in brief.insights]
    assert statements == [
        "Adzuna lists 211 live ads for this search; 50 job ads were analysed.",
        "33 of 50 dated postings (66%) went up in the last 14 days.",
        "The top hiring employers are Lumen Analytics Labs (3), Marketlens Research (2), "
        "Northgate Systems (2), Orbit Digital (2) and TalentHive (2).",
        "Senior level: 16 of 21 postings that state a level (76%).",
        "Median stated pay is ₹14.5 LPA, from 7 salaries. "
        "The typical pay range (middle half of salaries) is ₹11 LPA to ₹15.5 LPA.",
        "7 of 50 postings (14%) state a salary.",
        "The most requested skills are SQL (4), Power BI (3) and Python (2), "
        "of 11 postings that list skills.",
    ]
    employers = brief.insights[2]
    assert employers.posting_count == 11, "all five employers' postings back the sentence"
    first, second, third = brief.summary.split(". ", 2)
    assert first == (
        "211 Data Analyst ads are listed on Adzuna in Bangalore, and 33 of the 50 analysed "
        "(66%) went up in the last 14 days"
    )
    assert second.startswith("Median stated pay is ₹")
    assert "confidence" not in brief.summary.casefold(), "plain words, not a confidence label"
    assert "from 7 stated salaries" in second
    assert "based on only 7 salaries, so treat it as a rough guide" in second
    assert third.startswith("Next step: show the salary range in the ad: 86%")
    assert "score" not in brief.summary.casefold()


@pytest.mark.usefixtures("valid_env")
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


@pytest.mark.usefixtures("valid_env")
@pytest.mark.parametrize(
    ("label", "reason"),
    [
        ("Competitive", "Strongest signal, freshness: 66% of postings went up in the last 14 days"),
        ("Favourable", "Strongest signal, market size: 211 ads listed on Adzuna"),
    ],
)
def test_the_template_reason_argues_for_its_own_label(label: str, reason: str) -> None:
    """Favourable is explained by the easiest signal, the others by the hardest."""
    state = fixture_state()
    outlook = state["metrics"].outlook.model_copy(update={"label": label})
    metrics = state["metrics"].model_copy(update={"outlook": outlook})
    context = BriefContext(
        role="Data Analyst",
        location="Bangalore",
        generated_at=datetime(2026, 12, 1, tzinfo=UTC),
        metrics=metrics,
        rules=rules_for(state),
        run_notes=run_notes(state, [], []),
    )
    brief = template_brief(context)
    assert brief.hiring_outlook.reason.startswith(reason)
    assert "0.59" not in brief.hiring_outlook.reason
    assert brief.hiring_outlook.score is not None, "brief.json keeps the score"


def test_suggested_title_keeps_the_drafts_title_case(install_models: InstallModels) -> None:
    def title_case(messages: list[BaseMessage]) -> dict[str, Any]:
        return draft_from_prompt(messages) | {"suggested_title": "Data  Analyst"}

    install_models([title_case])
    brief = write_brief(fixture_state())["brief"]
    assert brief.recommendations.suggested_title == "Data Analyst"


def test_a_brief_from_a_later_model_says_so(install_models: InstallModels) -> None:
    install_models([ConnectionError("504")], [draft_from_prompt])
    update = write_brief(fixture_state())
    note = (
        "The brief was worded by openai:fallback-model: "
        "anthropic:quality-model failed or was out of quota."
    )
    assert update["tech_notes"] == [note]
    assert update["brief"].run_notes.technical.notes[-1] == note
    assert note not in update["brief"].run_notes.warnings


def test_cache_hits_reach_the_run_notes(install_models: InstallModels) -> None:
    install_models([draft_from_prompt])
    state = fixture_state()
    state["extraction_cache_hits"] = 50
    assert write_brief(state)["brief"].run_notes.technical.extraction_cache_hits == 50


# ---------------------------------------------------------------------------
# The prompt
# ---------------------------------------------------------------------------
def test_prompt_fixes_the_summary_shape_and_names_no_tool() -> None:
    """Naming a tool, even to forbid it, primed gpt-oss-120b to call a made-up one."""
    assert "1. Market size and pace" in SYSTEM_PROMPT
    assert "Never mention a score (the outlook's is internal)" in SYSTEM_PROMPT
    assert "at most ONE per metric group" in SYSTEM_PROMPT
    assert "Reply with a single BriefDraft object" in SYSTEM_PROMPT
    assert "tool" not in SYSTEM_PROMPT.lower()
    assert "Example of an EXCELLENT insight" in SYSTEM_PROMPT
    assert "Example of a BAD insight" in SYSTEM_PROMPT


def test_prompt_contains_the_fact_sheet_and_tips_and_no_raw_postings() -> None:
    state = fixture_state()
    rules = rules_for(state)
    messages = build_write_brief_messages(
        state["request"], "Bangalore", [], rules, outlook_lines(state["metrics"]), [], []
    )
    prompt = str(messages[-1].content)
    for key, fact in rules.facts.items():
        assert f"- {key} [{fact.group}]: {fact.text} [" in prompt
    assert all(f"- {key}: {tip.text}" in prompt for key, tip in rules.tips.items())
    assert "8000000042" not in prompt, "no posting ids or raw postings reach the model"


def test_a_list_insight_carries_every_listed_employers_evidence(
    install_models: InstallModels,
) -> None:
    """A draft may cite four keys at most; code adds the rest of the list it names."""

    def one_key(messages: list[BaseMessage]) -> dict[str, Any]:
        draft = draft_from_prompt(messages)
        for insight in draft["insights"]:
            if "demand.top_employers[0]" in insight["metric_keys"]:
                insight["metric_keys"] = ["demand.top_employers[0]"]
        return draft

    install_models([one_key])
    brief = write_brief(fixture_state())["brief"]
    employers = next(i for i in brief.insights if "Lumen" in i.statement)
    assert employers.posting_count == 11


def test_the_prompt_lists_the_required_facts() -> None:
    state = fixture_state()
    rules = rules_for(state)
    messages = build_write_brief_messages(state["request"], "Bangalore", [], rules, [], [], [])
    prompt = str(messages[-1].content)
    assert "REQUIRED (one insight per line, stating every figure and name on it)" in prompt
    assert (
        "- [employers] the top hiring employers with their counts: Lumen Analytics Labs (3), "
        "Marketlens Research (2), Northgate Systems (2), Orbit Digital (2), TalentHive (2) "
        "| metric_keys: demand.top_employers[0]"
    ) in prompt
    assert "Each REQUIRED line is one insight" in SYSTEM_PROMPT


def test_required_facts_of_one_group_share_a_line_within_the_key_limit() -> None:
    """A real Flash-Lite draft split pay across groups; Groq cited 5 employer keys (max 4)."""
    lines = required_lines(rules_for(fixture_state()).required)
    assert [line.split("]")[0] for line in lines] == [
        "- [volume",
        "- [freshness",
        "- [employers",
        "- [pay_level",
        "- [pay_disclosure",
        "- [skills",
    ]
    assert lines[3] == (
        "- [pay_level] the median pay: ₹14.5 LPA + the typical pay range: ₹11 LPA to ₹15.5 LPA "
        "| metric_keys: salary.median, salary.range"
    )
    for line in lines:
        assert len(line.split("metric_keys: ")[1].split(", ")) <= 4


@pytest.mark.parametrize(
    ("level", "title", "note", "example"),
    [
        ("any", "Data Analyst", "add the level you are hiring for (see the job ad tips)",
         "(e.g. 'Senior Data Analyst' or 'Data Analyst II')"),
        ("senior", "Senior Data Analyst", "", "(e.g. 'Senior Data Analyst')"),
        ("junior", "Junior Data Analyst", "", "(e.g. 'Junior Data Analyst')"),
    ],
)  # fmt: skip
def test_the_title_and_the_level_tip_agree(
    install_models: InstallModels, level: Seniority, title: str, note: str, example: str
) -> None:
    """The tip says 'make the level explicit'; a bare title beside it would contradict it."""

    def titled(messages: list[BaseMessage]) -> dict[str, Any]:
        return draft_from_prompt(messages) | {"suggested_title": "Data Analyst"}

    install_models([titled])
    state = fixture_state()
    state["request"] = state["request"].model_copy(update={"seniority": level})
    recs = write_brief(state)["brief"].recommendations
    tip = next(t for t in recs.ad_tips if t.key == "tip.level_in_title")
    assert (recs.suggested_title, recs.title_note) == (title, note)
    assert example in tip.text


def test_pay_is_not_called_skewed_without_a_dominant_level() -> None:
    state = fixture_state()
    for pid, item in state["extractions"].items():
        state["extractions"][pid] = item.model_copy(update={"seniority": "any"})
    reason = build_metrics(state)[0].confidence["compensation"].reason
    assert "skewed" not in reason


@pytest.mark.parametrize("extras", [0, 12])
def test_only_analysed_broadened_postings_change_the_label(extras, install_models):
    state = fixture_state()
    state["approved_scope"] = state["plan"]
    state["plan"] = state["plan"].model_copy(
        update={"location": "India", "location_scope": "country"}
    )
    ids = list(state["extractions"])[:extras]
    state["wider_ids"] = [*ids, "lost"]
    for pid in ids:
        state["postings"][pid].location = "Pune"
    state["metrics"], _ = build_metrics(state)
    install_models([draft_from_prompt])
    brief = write_brief(state)["brief"]
    label = "Bangalore" + (" + 12 elsewhere in India" if extras else "")
    assert brief.location == label
    assert label in brief.summary
    assert f"Location analysed: {label}." in brief.run_notes.assumptions
    assert state["metrics"].elsewhere_ids == ids


def test_national_claim_is_replaced_even_if_the_city_already_appears():
    from scout.brief.assemble import scope_summary

    text = "Bangalore — a search across India found 50 ads. Lead with SQL."
    summary = scope_summary(text, "Data Analyst", "Bangalore", fixture_state()["metrics"])
    assert "in Bangalore" in summary
    assert "across India" not in summary
    assert summary.endswith("Lead with SQL.")


def test_a_one_sentence_lead_without_the_location_is_rewritten_not_prefixed():
    from scout.brief.assemble import scope_summary

    text = "For Data Analyst Intern in India, 18 postings were analysed."
    location = "India (country-wide, remote)"
    summary = scope_summary(text, "Data Analyst Intern", location, fixture_state()["metrics"])
    assert summary.count(location) == 1
    assert not summary.startswith(f"{location} —")


def test_the_brief_title_keeps_the_requested_level(install_models: InstallModels) -> None:
    install_models([ConnectionError("down")], [ConnectionError("down")])
    state = fixture_state()
    state["request"] = state["request"].model_copy(update={"seniority": "intern"})
    brief = write_brief(state)["brief"]
    assert brief.role == "Data Analyst Intern"
    assert "Data Analyst Intern" in brief.summary


def test_the_request_line_leads_with_the_resolved_role_not_the_clients_words() -> None:
    """Tricky input: 'Engineer, Texas' clarified to Software Engineer. Shown the raw text
    first, a model opened the summary 'For Engineer, Texas'."""
    state = fixture_state()
    request = state["request"].model_copy(
        update={"raw_text": "Engineer, Texas", "role": "Software Engineer"}
    )
    messages = build_write_brief_messages(request, "Texas", [], rules_for(state), [], [], [])
    prompt = str(messages[-1].content)
    assert prompt.startswith(
        'REQUEST: role: Software Engineer; place: Texas (the client wrote: "Engineer, Texas")'
    )
    assert "Sentence one names the REQUEST role and place" in SYSTEM_PROMPT
