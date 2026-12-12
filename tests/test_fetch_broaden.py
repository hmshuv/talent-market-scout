"""fetch and broaden as plain functions: strategy order, the shared threshold, accounting."""

from __future__ import annotations

from typing import Any

import pytest

from scout.config import ConfigError
from scout.nodes import fetch as fetch_module
from scout.nodes.broaden import broaden, next_broadening, should_broaden
from scout.nodes.fetch import fetch
from scout.schemas import SearchPlan
from scout.state import ScoutState
from scout.tools.adzuna import SearchResult
from tests.fakes import make_postings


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
    state: ScoutState = {"plan": plan(), "postings": {p.id: p for p in make_postings(7, "a")}}
    update = broaden(state)
    assert update["plan"].max_days_old == 90
    assert update["broaden_attempts"] == 1
    assert update["warnings"] == [
        "Only 7 postings (target 30): widened to postings from the last 90 days (was 30)."
    ]


# ---------------------------------------------------------------------------
# fetch
# ---------------------------------------------------------------------------
class RecordingTool:
    def __init__(self, result: SearchResult | Exception) -> None:
        self.result = result
        self.calls: list[dict[str, Any]] = []

    def invoke(self, args: dict[str, Any]) -> SearchResult:
        self.calls.append(args)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def test_fetch_passes_the_plan_and_thread_id_and_adds_only_new_postings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    old = make_postings(2, "old")
    result = SearchResult(postings=[old[0], *make_postings(3, "new")], raw_count=6)
    tool = RecordingTool(result)
    monkeypatch.setattr(fetch_module, "search_jobs", tool)
    state: ScoutState = {
        "plan": plan(),
        "postings": {p.id: p for p in old},
        "raw_fetched_count": 10,
        "broaden_attempts": 2,
    }
    update = fetch(state, {"configurable": {"thread_id": "thread-9"}})
    assert tool.calls[0]["run_id"] == "thread-9"
    assert tool.calls[0]["title_variants"] == ["data analyst"]
    assert sorted(update["postings"]) == ["new-0", "new-1", "new-2"]
    assert update["raw_fetched_count"] == 16
    assert update["warnings"] == [
        "Only 5 postings after 2 of 2 broadening step(s) (target 30); figures from this "
        "sample carry lower confidence."
    ]


def test_fetch_turns_a_config_error_into_a_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    error = ConfigError(["ADZUNA_APP_ID is required when ADZUNA_MODE=live."])
    monkeypatch.setattr(fetch_module, "search_jobs", RecordingTool(error))
    update = fetch({"plan": plan()}, {})
    assert update["postings"] == {}
    assert update["warnings"][0].startswith("Job search failed: Configuration problem.")
    assert len(update["warnings"]) == 1, "a broaden step follows, so no thin-sample warning yet"
