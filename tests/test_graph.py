"""The compiled graph end to end: real interrupts and checkpoints, scripted LLM and search.

Covers the required paths: clear request, clarify then resume, vague answers ending in a stop
notice, LLM down, plan approval with and without edits, broadening capped at 2, API down,
progress events, and a replay run on the real recorded Adzuna fixture.
"""

from __future__ import annotations

import shutil
import sqlite3
from pathlib import Path
from typing import Any

import respx

from scout.graph import build_graph, memory_checkpointer, route_after_fetch
from scout.nodes.clarify import NO_ANSWER
from scout.schemas import HiringRequest, SearchPlan
from scout.tools.adzuna import FIXTURES_DIR, SearchResult
from tests.fakes import InstallModels, InstallSearch

RAW = "data analyst bangalore"
FAST = "anthropic:fast-model"
CONFIG: Any = {"configurable": {"thread_id": "t1"}}
REPO_FIXTURE = Path(__file__).parents[1] / "fixtures" / "adzuna" / "aef7492f86fcec2d.json"


def assessment(clear: bool, questions: list[str] | None = None, **parsed: Any) -> dict[str, Any]:
    return {
        "is_clear": clear,
        "ambiguities": [] if clear else ["location missing"],
        "questions": questions or [],
        "parsed": {"raw_text": RAW, **parsed},
    }


CLEAR = assessment(True, role="Data Analyst", location="Bangalore", country_code="in")
VAGUE = assessment(False, ["Which city?"], role="Data Analyst")
PLAN = {
    "title_variants": ["data analyst", "business intelligence analyst"],
    "location": "Bengaluru",  # the LLM 'corrects' the city; code pins it back
    "country_code": "in",
    "max_days_old": 30,
    "target_postings": 100,
    "rationale": "Same job under two common titles.",
}


def start(graph: Any, raw: str = RAW) -> dict[str, Any]:
    return graph.invoke({"request": HiringRequest(raw_text=raw)}, CONFIG)  # type: ignore[no-any-return]


def resume(graph: Any, paused: dict[str, Any], value: Any) -> dict[str, Any]:
    """Answer the pending pause the way clients must: keyed by interrupt id."""
    from langgraph.types import Command

    pause = paused["__interrupt__"][0]
    return graph.invoke(Command(resume={pause.id: value}), CONFIG)  # type: ignore[no-any-return]


def pause_kind(result: dict[str, Any]) -> str:
    return str(result["__interrupt__"][0].value["kind"])


def new_graph() -> Any:
    return build_graph(checkpointer=memory_checkpointer())


# ---------------------------------------------------------------------------
# Intake, clarify and the stop notice
# ---------------------------------------------------------------------------
def test_clear_request_plans_pauses_for_approval_then_fetches(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    install_models([CLEAR, PLAN])
    search = fake_search(50)
    graph = new_graph()
    paused = start(graph)
    assert pause_kind(paused) == "approve_plan"
    proposed = paused["__interrupt__"][0].value["plan"]
    assert proposed["location"] == "Bangalore"
    assert proposed["title_variants"] == ["data analyst", "business intelligence analyst"]
    assert search.plans == [], "nothing is fetched before approval"

    result = resume(graph, paused, "approve")
    assert "__interrupt__" not in result
    assert len(result["postings"]) == 50
    assert result["raw_fetched_count"] == 50
    assert result.get("broaden_attempts", 0) == 0
    assert result["models_used"] == [FAST, FAST]
    assert result["warnings"] == []


def test_clarify_then_resume_reaches_plan(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    primary, _ = install_models([VAGUE, CLEAR, PLAN])
    fake_search(40)
    graph = new_graph()
    paused = start(graph)
    assert pause_kind(paused) == "clarify"
    assert paused["__interrupt__"][0].value["questions"] == ["Which city?"]

    paused = resume(graph, paused, ["Bangalore"])
    assert pause_kind(paused) == "approve_plan"
    assert "A: Bangalore" in str(primary.prompts[1][-1].content)
    result = resume(graph, paused, "approve")
    assert result["clarify_rounds"] == 1
    assert len(result["postings"]) == 40


def test_vague_answers_end_with_a_stop_notice_after_two_rounds(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    install_models([VAGUE, VAGUE, VAGUE])
    search = fake_search()
    graph = new_graph()
    paused = resume(graph, start(graph), ["not sure"])
    result = resume(graph, paused, [""])
    assert "__interrupt__" not in result, "no third question"
    assert [qa.answer for qa in result["clarifications"]] == ["not sure", NO_ANSWER]
    notice = result["stop_notice"]
    assert notice.reason == "still_unclear"
    assert notice.understood == ["Role: Data Analyst", "Answers given: 2"]
    assert notice.missing == ["A city in India, the US or the UK."]
    assert notice.example_requests == ["Data Analyst, Bangalore", "Data Analyst, London"]
    assert search.plans == []


def test_llm_down_at_intake_ends_with_a_stop_notice(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    install_models([ConnectionError("down")], [ConnectionError("down")])
    fake_search()
    result = start(new_graph())
    assert result["stop_notice"].reason == "not_understood"
    assert result["stop_notice"].example_requests == [
        "Data Analyst, Bangalore",
        "Backend Engineer, London",
    ]
    assert result["warnings"][0].startswith("Could not interpret the request")


# ---------------------------------------------------------------------------
# Plan and approval
# ---------------------------------------------------------------------------
def test_plan_llm_down_falls_back_to_the_requested_title(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    install_models([CLEAR, ConnectionError("down")], [ConnectionError("down")])
    fake_search(50)
    graph = new_graph()
    paused = start(graph)
    assert paused["__interrupt__"][0].value["plan"]["title_variants"] == ["data analyst"]
    result = resume(graph, paused, None)
    assert result["warnings"][0].startswith("Planning model failed")
    assert len(result["postings"]) == 50


def test_plan_edits_are_applied_logged_and_searched(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    install_models([CLEAR, PLAN])
    search = fake_search(50)
    graph = new_graph()
    result = resume(graph, start(graph), {"max_days_old": "60", "title_variants": ["data analyst"]})
    assert (search.plans[0].max_days_old, search.plans[0].title_variants) == (60, ["data analyst"])
    assert result["plan_edits"] == [
        "max_days_old: 30 -> 60",
        "title_variants: ['data analyst', 'business intelligence analyst'] -> ['data analyst']",
    ]


def test_invalid_plan_edits_are_ignored_with_warnings(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    install_models([CLEAR, PLAN])
    search = fake_search(50)
    graph = new_graph()
    result = resume(graph, start(graph), {"max_days_old": 999, "colour": "red"})
    assert search.plans[0].max_days_old == 30
    assert result.get("plan_edits", []) == []
    assert result["warnings"][0] == "Ignored unknown plan field(s): colour."
    assert result["warnings"][1].startswith("Ignored plan edits (max_days_old: Input should be")


# ---------------------------------------------------------------------------
# Fetch and the broaden loop
# ---------------------------------------------------------------------------
def approved_run(install_models: InstallModels) -> dict[str, Any]:
    install_models([CLEAR, PLAN])
    graph = new_graph()
    return resume(graph, start(graph), "approve")


def test_broaden_is_capped_at_two_and_reported(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    search = fake_search(5, 5, 5)
    result = approved_run(install_models)
    searched = [(plan.max_days_old, plan.location) for plan in search.plans]
    assert searched == [(30, "Bangalore"), (90, "Bangalore"), (90, "India")]
    assert result["broaden_attempts"] == 2
    assert len(result["postings"]) == 15
    assert result["warnings"] == [
        "Only 5 postings (target 30): widened to postings from the last 90 days (was 30).",
        "Only 10 postings (target 30): widened the search from Bangalore to all of India, "
        "so demand and pay figures describe India, not Bangalore alone.",
        "Only 15 postings after 2 of 2 broadening step(s) (target 30); figures from this "
        "sample carry lower confidence.",
    ]


def test_broadening_stops_once_there_are_enough_postings(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    search = fake_search(10, 25)
    result = approved_run(install_models)
    assert len(search.plans) == 2
    assert result["broaden_attempts"] == 1
    assert len(result["postings"]) == 35
    assert not any("lower confidence" in warning for warning in result["warnings"])


def test_api_down_runs_to_the_end_with_warnings(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    down = SearchResult(postings=[], warnings=["Adzuna request failed after 3 tries: 503."])
    search = fake_search(down, down, sqlite3.OperationalError("disk I/O error"))
    result = approved_run(install_models)
    assert len(search.plans) == 3
    assert result.get("postings", {}) == {}
    assert result["warnings"].count("Adzuna request failed after 3 tries: 503.") == 2
    assert "Job search failed: disk I/O error" in result["warnings"]
    assert result["warnings"][-1].startswith("Only 0 postings after 2 of 2")


def test_route_after_fetch_reads_only_state() -> None:
    plan = SearchPlan(
        title_variants=["data analyst"], location="India", country_code="in",
        max_days_old=180, rationale="r",
    )  # fmt: skip
    assert route_after_fetch({"plan": plan, "postings": {}}) == "analyse", "nothing left to widen"
    plan_30 = plan.model_copy(update={"max_days_old": 30})
    assert route_after_fetch({"plan": plan_30, "postings": {}}) == "broaden"
    assert route_after_fetch({"plan": plan_30, "broaden_attempts": 2}) == "analyse"


# ---------------------------------------------------------------------------
# Progress events and the real replay fixture
# ---------------------------------------------------------------------------
def test_every_step_streams_progress_events(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    install_models([CLEAR, PLAN])
    fake_search(50)
    graph = new_graph()
    events = list(
        graph.stream({"request": HiringRequest(raw_text=RAW)}, CONFIG, stream_mode="custom")
    )
    from langgraph.types import Command

    pause_id = graph.get_state(CONFIG).interrupts[0].id
    events += list(
        graph.stream(Command(resume={pause_id: "approve"}), CONFIG, stream_mode="custom")
    )
    assert [(event["node"], event["message"].split(":")[0]) for event in events] == [
        ("intake", "Reading the request"),
        ("intake", "Request understood"),
        ("plan", "Planning the search"),
        ("plan", "Proposed"),
        ("approve_plan", "Plan approved as proposed"),
        ("fetch", "Searching Adzuna"),
        ("fetch", "Found 50 postings, 50 new (50 in total)"),
    ]


def test_replay_run_on_the_recorded_fixture_makes_no_http_calls(
    install_models: InstallModels,
) -> None:
    """The real Adzuna client in replay mode, on the committed Bangalore recording."""
    FIXTURES_DIR.mkdir(parents=True)
    shutil.copy(REPO_FIXTURE, FIXTURES_DIR / REPO_FIXTURE.name)
    with respx.mock(assert_all_mocked=True):  # any HTTP request would fail the test
        result = approved_run(install_models)
    assert len(result["postings"]) == 50
    assert (
        result["queries_run"][0] == "'data analyst' in bangalore (in) page 1: 50 postings [fixture]"
    )
    assert result["warnings"][0].startswith(
        "No replay fixture for 'business intelligence analyst' in bangalore"
    )
