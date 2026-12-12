"""Tests for intake, clarify and route_after_intake, alone and wired into a real graph.

The graph tests use LangGraph's InMemorySaver and real interrupts; the LLM is a scripted fake.
"""

from __future__ import annotations

from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from scout.graph import route_after_intake
from scout.nodes.clarify import NO_ANSWER, clarify, pair_answers
from scout.nodes.intake import LOCATION_QUESTION, MAX_CLARIFY_ROUNDS, ROLE_QUESTION, intake
from scout.nodes.stop import stop
from scout.prompts.intake import SYSTEM_PROMPT, build_intake_messages
from scout.schemas import QA, HiringRequest
from scout.state import ScoutState
from tests.fakes import InstallModels

RAW = "data analyst bangalore"
FAST = "anthropic:fast-model"


def reply(clear: bool, questions: list[str] | None = None, **parsed: Any) -> dict[str, Any]:
    return {
        "is_clear": clear,
        "ambiguities": [] if clear else ["role is vague"],
        "questions": questions or [],
        "parsed": {"raw_text": "LLM rewrote this", **parsed},
    }


CLEAR = reply(True, role="Data Analyst", location="Bangalore", country_code="in")
VAGUE = reply(False, ["Which city: Bangalore, Pune or other?"], role="Data Analyst")


def state(**extra: Any) -> ScoutState:
    return ScoutState(request=HiringRequest(raw_text=RAW), **extra)  # type: ignore[typeddict-item]


# ---------------------------------------------------------------------------
# intake
# ---------------------------------------------------------------------------
def test_clear_request_is_parsed_with_code_owned_fields(install_models: InstallModels) -> None:
    install_models([CLEAR])
    update = intake(state())
    request = update["request"]
    assert (request.role, request.location, request.country_code) == (
        "Data Analyst",
        "Bangalore",
        "in",
    )
    assert request.raw_text == RAW, "raw text is the user's, never the LLM's rewrite"
    assert request.currency == "INR", "currency follows country, set by code"
    assert (update["pending_questions"], update["models_used"]) == ([], [FAST])


def test_unclear_request_produces_questions(install_models: InstallModels) -> None:
    install_models([VAGUE])
    assert intake(state())["pending_questions"] == ["Which city: Bangalore, Pune or other?"]


def test_clear_verdict_with_missing_fields_is_not_trusted(install_models: InstallModels) -> None:
    """Tricky case: the LLM says clear but gave no location; code asks instead of searching."""
    install_models([reply(True, role="Data Analyst")])
    assert intake(state())["pending_questions"] == [LOCATION_QUESTION]


def test_clear_verdict_with_nothing_parsed_asks_for_both(install_models: InstallModels) -> None:
    install_models([reply(True)])
    assert intake(state())["pending_questions"] == [ROLE_QUESTION, LOCATION_QUESTION]


def test_out_of_rounds_but_searchable_proceeds_with_a_warning(
    install_models: InstallModels,
) -> None:
    install_models(
        [
            reply(
                False,
                ["Senior or junior?"],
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
    assert update["warnings"] == ["Stopped: no usable location after 2 clarification rounds."]
    assert route_after_intake({**state(), **update}) == "stop"  # type: ignore[typeddict-item]


def test_llm_failure_is_a_warning_and_ends_the_run(install_models: InstallModels) -> None:
    install_models([TimeoutError("slow")], [ConnectionError("down")])
    update = intake(state())
    assert update["pending_questions"] == []
    assert update["warnings"][0].startswith(
        "Could not interpret the request: No valid ClarityAssessment"
    )
    assert route_after_intake({**state(), **update}) == "stop"  # type: ignore[typeddict-item]


def test_intake_sends_previous_answers_to_the_llm(install_models: InstallModels) -> None:
    primary, _ = install_models([CLEAR])
    intake(state(clarifications=[QA(question="Which city?", answer="Bangalore")]))
    sent = str(primary.prompts[0][-1].content)
    assert "Q: Which city?" in sent
    assert "A: Bangalore" in sent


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
    assert [(qa.question, qa.answer) for qa in pair_answers(questions, raw)] == expected


@pytest.mark.parametrize(
    ("update", "route"),
    [
        ({"pending_questions": ["City?"]}, "clarify"),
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
    for rule in ("India", "never ask about them", "1 to 3 questions", "Example", "Title Case"):
        assert rule in SYSTEM_PROMPT
    assert "Clarifications so far:\nnone" in str(build_intake_messages(RAW, [])[1].content)


# ---------------------------------------------------------------------------
# In a real graph: interrupts, resume and the round cap
# ---------------------------------------------------------------------------
def build_test_graph() -> Any:
    """intake/clarify exactly as production wires them; plan is a marker for 'reached plan'."""
    graph = StateGraph(ScoutState)
    graph.add_node("intake", intake)
    graph.add_node("clarify", clarify)
    graph.add_node("plan", lambda s: {"warnings": ["reached plan"]})
    graph.add_node("stop", stop)
    graph.add_edge(START, "intake")
    graph.add_conditional_edges(
        "intake", route_after_intake, {"clarify": "clarify", "plan": "plan", "stop": "stop"}
    )
    graph.add_edge("clarify", "intake")
    graph.add_edge("plan", END)
    graph.add_edge("stop", END)
    return graph.compile(checkpointer=InMemorySaver())


CONFIG = {"configurable": {"thread_id": "t1"}}


def start(graph: Any) -> dict[str, Any]:
    return graph.invoke({"request": HiringRequest(raw_text=RAW)}, CONFIG)  # type: ignore[no-any-return]


def test_graph_clear_path_reaches_plan_without_asking(install_models: InstallModels) -> None:
    install_models([CLEAR])
    result = start(build_test_graph())
    assert "__interrupt__" not in result
    assert result["warnings"] == ["reached plan"]
    assert result.get("clarify_rounds", 0) == 0


def test_graph_clarify_then_resume(install_models: InstallModels) -> None:
    primary, _ = install_models([VAGUE, CLEAR])
    graph = build_test_graph()
    paused = start(graph)
    question = paused["__interrupt__"][0].value
    assert question["questions"] == ["Which city: Bangalore, Pune or other?"]
    assert (question["round"], question["max_rounds"]) == (1, 2)

    result = graph.invoke(Command(resume="Bangalore"), CONFIG)
    assert result["warnings"] == ["reached plan"]
    assert result["clarify_rounds"] == 1
    assert [(qa.question, qa.answer) for qa in result["clarifications"]] == [
        ("Which city: Bangalore, Pune or other?", "Bangalore")
    ]
    assert result["request"].location == "Bangalore"
    assert "A: Bangalore" in str(primary.prompts[1][-1].content)


def test_graph_vague_answers_stop_after_two_rounds(install_models: InstallModels) -> None:
    install_models([VAGUE, VAGUE, VAGUE])
    graph = build_test_graph()
    assert "__interrupt__" in start(graph)
    assert "__interrupt__" in graph.invoke(Command(resume="not sure"), CONFIG)
    result = graph.invoke(Command(resume=""), CONFIG)
    assert "__interrupt__" not in result, "no third question"
    assert result["clarify_rounds"] == MAX_CLARIFY_ROUNDS
    assert [qa.answer for qa in result["clarifications"]] == ["not sure", NO_ANSWER]
    assert result["warnings"] == ["Stopped: no usable location after 2 clarification rounds."]
    assert result["stop_notice"].reason == "still_unclear"


def test_graph_with_llm_down_ends_with_a_warning(install_models: InstallModels) -> None:
    install_models([ConnectionError("down")], [ConnectionError("down")])
    result = start(build_test_graph())
    assert "__interrupt__" not in result
    assert result["warnings"][0].startswith("Could not interpret the request")
    assert result["stop_notice"].reason == "not_understood"
