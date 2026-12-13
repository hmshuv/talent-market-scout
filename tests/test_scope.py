"""Search scope from the knowledge base: a state is searched as a region whatever was proposed."""

from __future__ import annotations

from typing import Any

import pytest

from scout.knowledge import place_scope
from scout.nodes import fetch as fetch_module
from scout.nodes.fetch import fetch
from scout.nodes.plan import known_scope
from scout.schemas import SearchPlan
from scout.sources.library import RecordedSearch
from tests.fakes import InstallModels, InstallSearch


def texas(**overrides: Any) -> SearchPlan:
    fields: dict[str, Any] = {
        "title_variants": ["software engineer"],
        "location": "Texas",
        "location_scope": "city",
        "country_code": "us",
        "rationale": "r",
    }
    return SearchPlan(**{**fields, **overrides})


@pytest.mark.parametrize(
    ("location", "country", "scope"),
    [
        ("Texas", "us", "region"),
        ("Austin, Texas", "us", "city"),
        ("Bangalore", "in", "city"),
        ("Texas", "gb", None),
        ("Atlantis", "us", None),
        ("", "us", None),
    ],
)
def test_the_knowledge_base_names_a_places_scope(
    location: str, country: str, scope: str | None
) -> None:
    assert place_scope(location, country) == scope


def test_a_state_proposed_as_a_city_is_searched_as_a_region() -> None:
    fixed, note = known_scope(texas())
    assert fixed.location_scope == "region"
    assert note == "Texas is a state or region, so it is searched as one (the plan said city)."


@pytest.mark.parametrize(
    "plan",
    [
        texas(location_scope="region"),
        texas(location="US", location_scope="country"),
        texas(location="Atlantis"),
        texas(location="Austin, Texas"),
    ],
)
def test_a_right_scope_a_country_or_an_unknown_place_is_left_alone(plan: SearchPlan) -> None:
    assert known_scope(plan) == (plan, None)


def test_fetch_corrects_the_scope_before_searching_and_traces_it(
    install_models: InstallModels,
    fake_search: InstallSearch,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The bug: the search tool sent location_scope 'city' for Texas."""
    events: list[tuple[str, str, dict[str, Any]]] = []
    monkeypatch.setattr(
        fetch_module, "emit", lambda kind, msg, **data: events.append((kind, msg, data))
    )
    args = {"title_variants": ["software engineer"], "location": "Texas", "country": "us"}
    install_models([args])
    searcher = fake_search(30)
    update = fetch({"plan": texas(), "broaden_attempts": 2}, {"configurable": {"thread_id": "t"}})
    assert [s.location_scope for s in searcher.searches] == ["region"]
    assert update["plan"].location_scope == "region"
    assert ("scope", "Texas is a state or region, so it is searched as one (the plan said city).",
            {"location": "Texas", "scope": "region"}) in events  # fmt: skip
    assert any("searched as one" in note for note in update["tech_notes"])


def test_a_right_scope_leaves_the_plan_untouched(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    install_models(
        [{"title_variants": ["software engineer"], "location": "Texas", "country": "us"}]
    )
    fake_search(30)
    update = fetch(
        {"plan": texas(location_scope="region"), "broaden_attempts": 2},
        {"configurable": {"thread_id": "t"}},
    )
    assert "plan" not in update


def test_replaying_a_recorded_state_search_edits_the_plan_to_a_region() -> None:
    recorded = RecordedSearch("jsearch", "software engineer", "texas", "us", False, 30, 3)
    assert recorded.plan_edits()["location_scope"] == "region"
    city = RecordedSearch("jsearch", "data analyst", "bangalore", "in", False, 30, 3)
    assert city.plan_edits()["location_scope"] == "city"
