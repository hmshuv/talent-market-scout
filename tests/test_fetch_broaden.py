"""fetch and broaden as plain functions: strategy order, the shared threshold, accounting."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import ToolCall

from scout.config import ConfigError
from scout.nodes import fetch as fetch_module
from scout.nodes.broaden import broaden, next_broadening, should_broaden
from scout.nodes.fetch import SearchArgs, _check_call, _run_search, fetch
from scout.schemas import SearchPlan
from scout.sources.search import SearchResult
from scout.state import ScoutState
from tests.fakes import InstallModels, InstallSearch, make_postings


def plan(**overrides: Any) -> SearchPlan:
    fields: dict[str, Any] = {
        "title_variants": ["data analyst"],
        "location": "Bangalore",
        "country_code": "in",
        "max_days_old": 30,
        "rationale": "r",
    }
    return SearchPlan(**{**fields, **overrides})


def test_broadening_order_is_recency_then_country_then_nothing() -> None:
    first = next_broadening(plan())
    assert first is not None
    assert (first.plan.max_days_old, first.plan.location) == (90, "Bangalore")
    second = next_broadening(first.plan)
    assert second is not None
    assert (second.plan.max_days_old, second.plan.location) == (90, "India")
    assert next_broadening(second.plan) is None


@pytest.mark.parametrize(
    ("country", "name"), [("in", "India"), ("gb", "UK"), ("us", "US")]
)  # fmt: skip
def test_already_old_postings_go_straight_to_the_whole_country(country: str, name: str) -> None:
    step = next_broadening(plan(max_days_old=120, country_code=country, location="X"))
    assert step is not None
    assert (step.plan.max_days_old, step.plan.location) == (120, name)


@pytest.mark.parametrize(
    ("postings", "attempts", "expected"),
    [(29, 0, True), (30, 0, False), (0, 1, True), (0, 2, False)],
)
def test_should_broaden_boundaries(postings: int, attempts: int, expected: bool) -> None:
    assert should_broaden(postings, attempts, plan()) is expected


def test_broaden_records_the_step_and_counts_the_attempt() -> None:
    update = broaden({"plan": plan(), "relevant_count": 7})
    assert update["plan"].max_days_old == 90
    assert update["broaden_attempts"] == 1
    assert update["warnings"] == [
        "Only 7 relevant postings (target 30): widened to postings from the last 90 days (was 30)."
    ]


# ---------------------------------------------------------------------------
# fetch: call checks, execution and accounting
# ---------------------------------------------------------------------------
def call(**args: Any) -> ToolCall:
    approved = {
        "title_variants": ["data analyst"], "location": "bangalore ", "country": "in",
        "max_days_old": 30,
    }  # fmt: skip
    return ToolCall(name="search_jobs", args={**approved, **args}, id="c1")


def test_a_call_matching_the_plan_is_accepted_case_insensitively() -> None:
    checked = _check_call(call(title_variants=["Data  Analyst"]), plan())
    assert isinstance(checked, SearchArgs)
    assert checked.target_postings == 100, "the model may leave target_postings to the default"


@pytest.mark.parametrize(
    ("args", "reason"),
    [
        ({"max_days_old": "soon"}, "invalid arguments (max_days_old:"),
        ({"location": "Pune"}, "outside the approved plan"),
        ({"title_variants": ["data analyst", "data scientist"]}, "outside the approved plan"),
        ({"country": "gb"}, "country or recency differs"),
    ],
)
def test_calls_outside_the_plan_are_refused(args: dict[str, Any], reason: str) -> None:
    checked = _check_call(call(**args), plan())
    assert isinstance(checked, str)
    assert reason in checked


class RecordingTool:
    def __init__(self, result: SearchResult | Exception) -> None:
        self.result = result
        self.calls: list[dict[str, Any]] = []

    def invoke(self, args: dict[str, Any]) -> SearchResult:
        self.calls.append(args)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def test_run_search_injects_the_run_id(monkeypatch: pytest.MonkeyPatch) -> None:
    tool = RecordingTool(SearchResult(postings=[]))
    monkeypatch.setattr(fetch_module, "search_jobs", tool)
    args = SearchArgs(title_variants=["data analyst"], location="Pune", country="in")
    _run_search(args, "thread-9")
    assert tool.calls == [{**args.model_dump(), "run_id": "thread-9"}]


def test_run_search_turns_a_config_error_into_a_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    error = ConfigError(["ADZUNA_APP_ID is required when ADZUNA_MODE=live."])
    monkeypatch.setattr(fetch_module, "search_jobs", RecordingTool(error))
    args = SearchArgs(title_variants=["data analyst"], location="Pune", country="in")
    result = _run_search(args, "r")
    assert result.postings == []
    assert result.warnings[0].startswith("Job search failed: Configuration problem.")


def test_fetch_uses_the_thread_id_and_adds_only_new_postings(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    install_models([call(location="Bangalore")["args"]])
    old = make_postings(2, "old")
    searcher = fake_search(SearchResult(postings=[old[0], *make_postings(3, "new")], raw_count=6))
    state: ScoutState = {
        "plan": plan(),
        "postings": {p.id: p for p in old},
        "raw_fetched_count": 10,
        "broaden_attempts": 2,
    }
    update = fetch(state, {"configurable": {"thread_id": "thread-9"}})
    assert searcher.run_ids == ["thread-9"]
    assert sorted(update["postings"]) == ["new-0", "new-1", "new-2"]
    assert (update["raw_fetched_count"], update["relevant_count"]) == (16, 5)
    assert update["warnings"] == [
        "Only 5 relevant postings after 2 of 2 broadening step(s) (target 30); figures from "
        "this sample carry lower confidence."
    ]


def test_fetch_records_adzunas_total_with_the_query_it_counts(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    """The API total has no posting ids, so the query is stored as its citation."""
    install_models([call(location="Bangalore")["args"]])
    result = SearchResult(postings=make_postings(3, "p"), total_available={"data analyst": 211})
    fake_search(result)
    update = fetch({"plan": plan(), "broaden_attempts": 2}, {"configurable": {"thread_id": "t"}})
    assert update["market_size"] == 211
    assert update["market_query"] == (
        'Adzuna search: "data analyst" in Bangalore, India, last 30 days'
    )


def test_fetch_without_a_total_leaves_market_size_unset(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    install_models([call(location="Bangalore")["args"]])
    fake_search(SearchResult(postings=make_postings(3, "p")))
    update = fetch({"plan": plan(), "broaden_attempts": 2}, {"configurable": {"thread_id": "t"}})
    assert {"market_size", "market_query"}.isdisjoint(update)
