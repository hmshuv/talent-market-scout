"""Ads found but not analysed: pause and say so, retry from the saved ads, or stop honestly.

Covers: every batch failing (pause, never "0 postings were found"), a minority failing
(the brief continues with the caveat), Retry analysis succeeding on the same thread with no
new search, Stop ending in a notice that lists the ads, and the pure routes.
"""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import BaseMessage

from scout.cli import answer as cli_answer
from scout.graph import route_after_analysis_failed, route_after_merge
from scout.llm import is_capacity_failure
from scout.nodes.merge import analysis_stalled
from scout.nodes.stop import format_stop_notice
from scout.schemas import AnalysisFailure, HiringRequest, SearchPlan
from tests.fakes import POSTING_ID, InstallModels, InstallSearch, analyse_or_write, make_postings
from tests.test_graph import (
    CLEAR,
    CONFIG,
    PLAN,
    RAW,
    new_graph,
    pause_kind,
    resume,
    search,
    start,
)

BUSY = Exception("Error code: 429 - rate limit reached for model")
DOWN = Exception("503 UNAVAILABLE: this model is currently experiencing high demand")
CAPACITY_MESSAGE = (
    "Found 30 ads but couldn't analyse them right now (the AI models are at capacity)."
)


def fail_to_analyse(graph: Any, install_models: InstallModels, *after: Any) -> dict[str, Any]:
    """Plan approved, 30 ads found, both models of the chain busy for the one batch."""
    install_models([CLEAR, PLAN, search(), BUSY, *after], [DOWN])
    return resume(graph, start(graph), "approve")


def test_all_ads_unanalysed_pauses_with_the_ads_and_never_reads_as_none_found(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    fake_search(30)
    graph = new_graph()
    paused = fail_to_analyse(graph, install_models)
    assert pause_kind(paused) == "analysis_failed"
    payload = paused["__interrupt__"][0].value
    assert payload["message"] == CAPACITY_MESSAGE
    assert payload["retry_note"] == "Retry analysis reuses these saved ads: no new job searches."
    assert [ad["id"] for ad in payload["ads"]] == [f"call1-{i}" for i in range(30)]
    assert "brief" not in graph.get_state(CONFIG).values


def test_retry_reuses_the_saved_ads_and_writes_the_brief_on_the_same_thread(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    searched = fake_search(30)
    graph = new_graph()
    paused = fail_to_analyse(graph, install_models, analyse_or_write(skills=["SQL"]))
    result = resume(graph, paused, "retry")
    assert len(searched.searches) == 1, "the retry made no job-API call"
    assert result["brief"].run_notes.postings_analysed == 30
    assert not any("could not be analysed" in w for w in result["warnings"])
    assert result["analysis_attempt"] == 1


def test_a_retry_that_fails_again_pauses_again_for_the_latest_attempt(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    fake_search(30)
    graph = new_graph()
    bad = {"items": "not a list"}
    paused = fail_to_analyse(graph, install_models, bad, bad)
    again = resume(graph, paused, "retry")
    payload = again["__interrupt__"][0].value
    assert payload["attempt"] == 1
    assert payload["message"].endswith("(the AI models didn't return a usable answer).")


def test_stop_lists_the_ads_with_links_and_no_figures(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    fake_search(30)
    graph = new_graph()
    result = resume(graph, fail_to_analyse(graph, install_models), "stop")
    notice = result["stop_notice"]
    assert (notice.reason, notice.message) == ("analysis_failed", CAPACITY_MESSAGE)
    assert len(notice.ads) == 30
    assert notice.example_requests == [RAW]
    assert "brief" not in result
    assert "Ads found (30):" in format_stop_notice(notice)


def drop_some(count: int) -> Any:
    """An extraction reply that leaves out the first ``count`` postings of the batch."""
    extract = analyse_or_write(skills=["SQL"])

    def reply(messages: list[BaseMessage]) -> dict[str, Any]:
        if not POSTING_ID.search(str(messages[-1].content)):
            return extract(messages)
        out = extract(messages)
        return {"items": out["items"][count:]}

    return reply


def test_a_minority_unanalysed_continues_with_the_caveat(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    fake_search(30)
    graph = new_graph()
    script = [CLEAR, PLAN, search(), drop_some(5), analyse_or_write(skills=["SQL"])]
    install_models(script)
    result = resume(graph, start(graph), "approve")
    assert result["brief"].run_notes.postings_analysed == 25
    assert any(w.startswith("5 of 30 postings could not be analysed") for w in result["warnings"])


@pytest.mark.parametrize(
    ("unanalysed", "fetched", "stalled"),
    [(30, 30, True), (16, 30, True), (15, 30, False), (5, 30, False), (0, 0, False)],
)
def test_analysis_stalls_when_more_than_half_is_unanalysed(
    unanalysed: int, fetched: int, stalled: bool
) -> None:
    assert analysis_stalled(unanalysed, fetched) is stalled
    postings = {f"p{i}": None for i in range(fetched)}
    state: Any = {"postings": postings, "unanalysed_ids": [f"p{i}" for i in range(unanalysed)]}
    assert route_after_merge(state) == ("analysis_failed" if stalled else "compute_metrics")


def test_after_the_pause_retry_fans_out_only_the_unanalysed_ads() -> None:
    postings = {p.id: p for p in make_postings(4, "p")}
    state: Any = {
        "postings": postings,
        "unanalysed_ids": ["p-1", "p-3"],
        "request": HiringRequest(raw_text=RAW, role="Data Analyst"),
        "plan": SearchPlan(**PLAN),
        "analysis_attempt": 1,
    }
    assert route_after_analysis_failed({**state, "retry_analysis": False}, 50) == "stop"
    [send] = route_after_analysis_failed({**state, "retry_analysis": True}, 50)
    assert [p.id for p in send.arg["postings"]] == ["p-1", "p-3"]
    assert send.arg["attempt"] == 1


@pytest.mark.parametrize(
    ("line", "capacity"),
    [
        ("google:x: skipped, quota used up until 14 Dec 2026 08:00 UTC (daily quota)", True),
        ("groq:y: RateLimitError: Error code: 429 - rate limit", True),
        ("google:x: GoogleAPIError: 503 UNAVAILABLE.", True),
        ("google:x: StalledError: no answer within 30s", True),
        ("openai:z: skipped, the node's model deadline was spent", True),
        ("google:x: InvalidOutputError: items: Input should be a valid list", False),
    ],
)
def test_capacity_failures_are_told_apart_from_bad_output(line: str, capacity: bool) -> None:
    assert is_capacity_failure(line) is capacity
    assert AnalysisFailure(attempt=0, capacity=capacity).capacity is capacity


def test_the_cli_offers_retry_by_default_and_lists_the_ads() -> None:
    said: list[str] = []
    payload = {
        "kind": "analysis_failed",
        "message": CAPACITY_MESSAGE,
        "retry_note": "Retry analysis reuses these saved ads: no new job searches.",
        "ads": [{"id": "a", "title": "Developer Advocate", "url": "https://example.com/a"}],
    }
    assert cli_answer(payload, lambda _: "", said.append) == "retry"
    assert cli_answer(payload, lambda _: "stop", said.append) == "stop"
    assert "  - Developer Advocate · https://example.com/a" in said
