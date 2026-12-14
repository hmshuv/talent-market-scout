"""Unit tests for intake, clarify and route_after_intake (graph runs are in test_graph.py)."""

from __future__ import annotations

from typing import Any

import pytest

from scout.analysis.hiring_terms import PPO_PREFERENCE
from scout.graph import route_after_intake
from scout.nodes.clarify import NO_ANSWER, pair_answers
from scout.nodes.intake import (
    LOCATION_QUESTION,
    MAX_CLARIFY_ROUNDS,
    ROLE_QUESTION,
    UNAVAILABLE,
    intake,
)
from scout.prompts.intake import SYSTEM_PROMPT, build_intake_messages
from scout.schemas import QA, ClarifyQuestion, HiringRequest
from scout.state import ScoutState
from tests.fakes import InstallModels

RAW = "data analyst bangalore"
FAST = "anthropic:fast-model"


def reply(
    clear: bool, questions: list[str] | None = None, about: str = "location", **parsed: Any
) -> dict[str, Any]:
    """A scripted intake reply; every question is about `about`."""
    return {
        "is_clear": clear,
        "ambiguities": [] if clear else ["role is vague"],
        "questions": [{"about": about, "text": q} for q in questions or []],
        "parsed": {"raw_text": "LLM rewrote this", **parsed},
    }


CLEAR = reply(True, role="Data Analyst", location="Bangalore", country_code="in")
VAGUE = reply(False, ["Where should we search? India · US · UK"], role="Data Analyst")


def state(raw: str = "research jobs", **extra: Any) -> ScoutState:
    return ScoutState(request=HiringRequest(raw_text=raw), **extra)  # type: ignore[typeddict-item]


def texts(questions: list[ClarifyQuestion]) -> list[str]:
    return [q.text for q in questions]


def answered(question: str, answer: str, about: str = "location") -> list[QA]:
    return [QA(question=question, answer=answer, about=about)]  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# intake
# ---------------------------------------------------------------------------
def test_clear_request_is_parsed_with_code_owned_fields(install_models: InstallModels) -> None:
    install_models([CLEAR])
    update = intake(state(RAW))
    request = update["request"]
    assert (request.role, request.location, request.country_code) == (
        "Data Analyst",
        "Bangalore",
        "in",
    )
    assert request.raw_text == RAW, "raw text is the user's, never the LLM's rewrite"
    assert request.currency == "INR", "currency follows country, set by code"
    assert request.location_scope == "city", "a named city with no scope is a city search"
    assert (update["pending_questions"], update["models_used"]) == ([], [FAST])


def test_unclear_request_produces_questions(install_models: InstallModels) -> None:
    install_models([VAGUE])
    pending = intake(state())["pending_questions"]
    assert texts(pending) == ["Where should we search? India · US · UK"]
    assert pending[0].about == "location"


def test_clear_verdict_with_missing_fields_is_not_trusted(install_models: InstallModels) -> None:
    """Tricky case: the LLM says clear but gave no location; code asks instead of searching."""
    install_models([reply(True, role="Data Analyst")])
    assert intake(state())["pending_questions"][0].about == "location"


def test_clear_verdict_with_nothing_parsed_asks_for_both(install_models: InstallModels) -> None:
    install_models([reply(True)])
    assert [q.about for q in intake(state())["pending_questions"]] == ["role", "location"]


def test_out_of_rounds_but_searchable_proceeds_with_a_warning(
    install_models: InstallModels,
) -> None:
    install_models(
        [
            reply(
                False,
                ["Which kind of analyst?"],
                about="role",
                role="Data Analyst",
                location="Pune",
                country_code="in",
            )
        ]
    )
    update = intake(state(clarify_rounds=MAX_CLARIFY_ROUNDS))
    assert update["pending_questions"] == []
    assert update["warnings"][0].startswith("Proceeding after 2 clarification rounds")
    assert route_after_intake({**state(), **update}) == "plan"  # type: ignore[typeddict-item]


def test_out_of_rounds_without_location_stops_with_a_warning(install_models: InstallModels) -> None:
    install_models([VAGUE])
    update = intake(state(clarify_rounds=MAX_CLARIFY_ROUNDS))
    assert update["warnings"] == ["Stopped: no usable country after 2 clarification rounds."]
    assert route_after_intake({**state(), **update}) == "stop"  # type: ignore[typeddict-item]


def test_llm_failure_is_a_warning_and_ends_the_run(install_models: InstallModels) -> None:
    """No model answered: the request was never read, so it must not be called unreadable."""
    install_models([TimeoutError("slow")], [ConnectionError("down")])
    update = intake(state())
    assert update["pending_questions"] == []
    assert update["models_unavailable"] is True
    assert update["warnings"] == [UNAVAILABLE]
    assert update["tech_notes"][0].startswith("Intake model failed: No valid ClarityAssessment")
    assert route_after_intake({**state(), **update}) == "stop"  # type: ignore[typeddict-item]


def test_replies_no_model_could_read_are_reported_as_unreadable(
    install_models: InstallModels,
) -> None:
    unreadable = {"is_clear": "perhaps"}
    install_models([unreadable, unreadable], [unreadable, unreadable])
    update = intake(state())
    assert update["models_unavailable"] is False
    assert update["warnings"] == ["The request could not be read automatically."]


def test_a_request_sent_as_json_is_read_like_the_apps(install_models: InstallModels) -> None:
    """LangGraph Studio posts the request as a dict; intake reads it as a HiringRequest."""
    install_models([CLEAR])
    update = intake({"request": {"raw_text": "Data Analyst, Bangalore"}})  # type: ignore[typeddict-item]
    assert (update["request"].role, update["request"].raw_text) == (
        "Data Analyst", "Data Analyst, Bangalore",
    )  # fmt: skip


def test_a_failed_read_still_leaves_a_request_for_the_stop_notice(
    install_models: InstallModels,
) -> None:
    install_models([TimeoutError("slow")], [ConnectionError("down")])
    update = intake({"request": {"raw_text": "Data Analyst"}})  # type: ignore[typeddict-item]
    assert update["request"] == HiringRequest(raw_text="Data Analyst")


def test_intake_sends_previous_answers_to_the_llm(install_models: InstallModels) -> None:
    primary, _ = install_models([CLEAR])
    intake(
        state(
            clarifications=[
                QA(question="Where should we search? India · US · UK", answer="Bangalore")
            ]
        )
    )
    sent = str(primary.prompts[0][-1].content)
    assert "Q: Where should we search? India · US · UK" in sent
    assert "A: Bangalore" in sent


# ---------------------------------------------------------------------------
# Location scope: a city is never required
# ---------------------------------------------------------------------------
def test_country_answer_is_a_country_wide_search(install_models: InstallModels) -> None:
    """The bug: 'AI Engineer remote intern + PPO', answered 'India', asked for a city."""
    install_models(
        [reply(False, ["Which city in India?"], role="AI Engineer + PPO", location="India",
               country_code="in", work_mode="remote")]
    )  # fmt: skip
    raw = "AI Engineer remote intern + PPO"
    update = intake(
        state(raw, clarifications=answered("Where should we search? India · US · UK", "India"))
    )
    request = update["request"]
    assert update["pending_questions"] == [], "no location question once a country is known"
    assert (request.location, request.location_scope, request.country_code) == (
        "India", "country", "in",
    )  # fmt: skip
    assert (request.role, request.seniority, request.work_mode) == (
        "AI Engineer",
        "intern",
        "remote",
    )
    assert request.preferences == [PPO_PREFERENCE]
    assert route_after_intake({**state(), **update}) == "plan"  # type: ignore[typeddict-item]


def test_vague_answer_with_a_known_country_is_country_wide(install_models: InstallModels) -> None:
    install_models(
        [
            reply(
                False,
                ["Where should we search? India · US · UK"],
                role="AI Engineer",
                country_code="in",
            )
        ]
    )
    update = intake(
        state(
            clarifications=answered(
                "Where should we search? India · US · UK", "anywhere from India"
            )
        )
    )
    assert update["pending_questions"] == []
    assert update["request"].location_scope == "country"
    assert update["assumptions"] == [
        "'anywhere from India' was read as anywhere in India: a country-wide search."
    ]


def test_vague_answer_with_no_country_defaults_and_never_asks_again(
    install_models: InstallModels,
) -> None:
    install_models([reply(False, ["Where should we search? India · US · UK"], role="Data Analyst")])
    update = intake(
        state(clarifications=answered("Where should we search? India · US · UK", "doesn't matter"))
    )
    request = update["request"]
    assert update["pending_questions"] == []
    assert (request.location, request.country_code, request.currency) == ("India", "in", "INR")
    assert update["assumptions"] == [
        "No country was named ('doesn't matter'), so all of India was searched."
    ]


def test_a_vague_answer_to_a_role_question_is_not_a_place(install_models: InstallModels) -> None:
    install_models([reply(False, ["Where should we search? India · US · UK"], role="Data Analyst")])
    update = intake(state(clarifications=answered("Which role?", "any", about="role")))
    assert texts(update["pending_questions"]) == ["Where should we search? India · US · UK"]


@pytest.mark.parametrize(
    ("parsed", "scope", "location", "work_mode"),
    [
        ({"location": "Texas", "location_scope": "region", "country_code": "us"},
         "region", "Texas", "any"),
        ({"location_scope": "remote", "country_code": "gb"}, "country", "UK", "remote"),
        ({"location": "United States", "country_code": "us"}, "country", "US", "any"),
        ({"country_code": "in"}, "country", "India", "any"),
    ],
    ids=["state", "remote-only", "country-name", "country-without-place"],
)  # fmt: skip
def test_place_is_read_into_a_scope(
    install_models: InstallModels, parsed: dict[str, Any], scope: str, location: str,
    work_mode: str,
) -> None:  # fmt: skip
    install_models([reply(True, role="Nurse", **parsed)])
    request = intake(state())["request"]
    assert (request.location_scope, request.location, request.work_mode) == (
        scope, location, work_mode,
    )  # fmt: skip


def test_intern_words_and_ppo_are_read_by_code(install_models: InstallModels) -> None:
    """The model missed both: code still reads them from the user's own words."""
    install_models([reply(True, role="Java Developer", location="Pune", country_code="in")])
    request = intake(state("fresher java developer pune, PPO preferred"))["request"]
    assert (request.seniority, request.preferences) == ("intern", [PPO_PREFERENCE])


# ---------------------------------------------------------------------------
# clarify and routing
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("questions", "raw", "expected"),
    [
        (["City?"], "Pune", [("City?", "Pune")]),
        (["City?", "Kind?"], ["Pune", "software"], [("City?", "Pune"), ("Kind?", "software")]),
        (["City?", "Kind?"], "Pune, software", [("City? / Kind?", "Pune, software")]),
        (["City?", "Kind?"], ["Pune"], [("City?", "Pune"), ("Kind?", NO_ANSWER)]),
        (["City?"], "   ", [("City?", NO_ANSWER)]),
        (["City?"], None, [("City?", NO_ANSWER)]),
    ],
    ids=["one", "list", "one-reply-for-all", "short-list", "blank", "none"],
)
def test_answers_are_paired_with_questions(
    questions: list[str], raw: object, expected: list[tuple[str, str]]
) -> None:
    asked = [ClarifyQuestion(about="location", text=q) for q in questions]
    assert [(qa.question, qa.answer) for qa in pair_answers(asked, raw)] == expected


def test_answers_keep_their_question_topic() -> None:
    asked = [ROLE_QUESTION, LOCATION_QUESTION]
    assert [qa.about for qa in pair_answers(asked, ["data", "India"])] == ["role", "location"]
    assert pair_answers(asked, "data, India")[0].about is None, "a mixed reply has no topic"


@pytest.mark.parametrize(
    ("update", "route"),
    [
        ({"pending_questions": [LOCATION_QUESTION]}, "clarify"),
        (
            {"request": HiringRequest(raw_text=RAW, role="DA", location="Pune", country_code="in")},
            "plan",
        ),
        ({"request": HiringRequest(raw_text=RAW, role="DA", location="Pune")}, "stop"),
        ({}, "stop"),
    ],
)
def test_route_after_intake(update: dict[str, Any], route: str) -> None:
    assert route_after_intake({**state(), **update}) == route  # type: ignore[typeddict-item]


def test_intake_prompt_states_its_rules_and_example() -> None:
    for rule in (
        "India", "never ask about them", "1 to 3 questions", "Example", "Title Case",
        "A city is NOT required", "pre-placement offer", "fresher",
        "Keep the user's own words", '"devops" -> "DevOps Engineer"', '("SDE-2" -> "mid")',
        "not remote work",
    ):  # fmt: skip
        assert rule in SYSTEM_PROMPT
    assert "Clarifications so far:\nnone" in str(build_intake_messages(RAW, [])[1].content)
