"""Location scope from plan to search: city, region, country-wide and the remote filter.

Covers the plan (pinned place, intern variant, the place label), the country-wide invariant,
scope-aware broadening, fetch's pinning of scope and remote on every search, the plain-words
searches and market query, and editing the scope at approval.
"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage

from scout.nodes.approve_plan import apply_plan_edits
from scout.nodes.broaden import next_broadening
from scout.nodes.fetch import SearchArgs, _check_call, market_query, plain_search
from scout.nodes.plan import describe_plan, fallback_plan, pin_to_request
from scout.schemas import HiringRequest, SearchPlan

INTERN = HiringRequest(
    raw_text="AI Engineer remote intern + PPO", role="AI Engineer", location="India",
    location_scope="country", country_code="in", seniority="intern", work_mode="remote",
)  # fmt: skip


def plan(**fields: Any) -> SearchPlan:
    data: dict[str, Any] = {
        "title_variants": ["data analyst"], "location": "Pune", "country_code": "in",
        "rationale": "r",
    }  # fmt: skip
    return SearchPlan.model_validate(data | fields)


# ---------------------------------------------------------------------------
# The plan
# ---------------------------------------------------------------------------
def test_an_intern_plan_is_remote_country_wide_and_says_intern() -> None:
    proposed = plan(title_variants=["machine learning intern"], location="Bengaluru")
    pinned = pin_to_request(proposed, INTERN)
    assert pinned.title_variants == ["ai engineer intern", "machine learning intern"]
    assert (pinned.location, pinned.location_scope, pinned.remote) == ("India", "country", True)
    assert pinned.place == "India (country-wide, remote)"
    assert describe_plan(pinned) == (
        "'ai engineer intern', 'machine learning intern' in India (country-wide, remote), "
        "posted in the last 30 days"
    )


def test_the_fallback_plan_keeps_the_scope_and_the_intern_level() -> None:
    fallback = fallback_plan(INTERN)
    assert (fallback.title_variants, fallback.place) == (
        ["ai engineer intern"], "India (country-wide, remote)",
    )  # fmt: skip


def test_a_region_plan_is_labelled_with_the_region() -> None:
    request = HiringRequest(
        raw_text="nurse, Texas", role="Nurse", location="Texas", location_scope="region",
        country_code="us",
    )  # fmt: skip
    pinned = pin_to_request(plan(country_code="us"), request)
    assert (pinned.location_scope, pinned.place) == ("region", "Texas")


def test_a_country_wide_plan_always_searches_the_country_by_name() -> None:
    """An edit to country scope that leaves a city behind must not split the sources
    (Adzuna country-wide, JSearch 'in Pune')."""
    assert plan(location_scope="country").location == "India"
    edited, log, _ = apply_plan_edits(plan(), {"location_scope": "country", "remote": True})
    assert (edited.location, edited.place) == ("India", "India (country-wide, remote)")
    assert log == [
        "location_scope: city -> country", "remote: False -> True",
    ]  # fmt: skip


# ---------------------------------------------------------------------------
# Broadening
# ---------------------------------------------------------------------------
def test_a_country_wide_search_only_widens_recency() -> None:
    first = next_broadening(plan(location_scope="country"))
    assert first is not None
    assert first.plan.max_days_old == 90
    assert next_broadening(first.plan) is None, "nothing is wider than the whole country"


def test_a_city_widens_to_a_country_wide_search() -> None:
    step = next_broadening(plan(max_days_old=90, remote=True))
    assert step is not None
    assert step.plan.place == "India (country-wide, remote)", "the remote filter is kept"
    assert step.note.startswith("widened the search from Pune to all of India")


# ---------------------------------------------------------------------------
# Fetch: scope and remote are set by code, never by the model
# ---------------------------------------------------------------------------
def test_a_model_call_is_pinned_to_the_plans_scope_and_remote_filter() -> None:
    approved = plan(location_scope="country", remote=True)
    call = AIMessage(
        content="",
        tool_calls=[{
            "name": "search_jobs", "id": "c1",
            "args": {"title_variants": ["data analyst"], "location": "India", "country": "in",
                     "max_days_old": 30, "target_postings": 100},
        }],
    ).tool_calls[0]  # fmt: skip
    args = _check_call(call, approved)
    assert isinstance(args, SearchArgs)
    assert (args.location_scope, args.remote) == ("country", True)


def test_searches_and_the_market_query_name_the_scope() -> None:
    args = SearchArgs(
        title_variants=["data analyst"], location="India", country="in",
        location_scope="country", remote=True,
    )  # fmt: skip
    assert plain_search("data analyst", args, {"Adzuna": 12}) == (
        "'data analyst' in all of India (remote), posted in the last 30 days: 12 postings"
    )
    country_wide = plan(location_scope="country", remote=True)
    assert market_query(country_wide) == (
        'Adzuna search: "data analyst remote" in all of India, last 30 days'
    )
    assert market_query(plan()) == 'Adzuna search: "data analyst" in Pune, India, last 30 days'
