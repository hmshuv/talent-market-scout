"""The replay library (sources/library.py) and the honest replay states it drives: the plan
check, the not_recorded stop notice, replay-only suggestions and the CLI's warning."""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path

import pytest

from scout.cli import recording_lines
from scout.nodes.approve_plan import recordings
from scout.nodes.stop import NOT_RECORDED, build_stop_notice
from scout.schemas import Country, HiringRequest, SearchPlan
from scout.sources.adzuna import AdzunaQuery
from scout.sources.jsearch import JSearchQuery
from scout.sources.library import check_plan, closest, library, recorded_searches
from scout.sources.store import FixtureStore
from scout.state import ScoutState


def record(query: JSearchQuery | AdzunaQuery, source: str) -> None:
    """Save a recording under its real key, as a live run does."""
    store = FixtureStore(Path(f"fixtures/live/{source}"))
    store.save(query.key, query.as_record(), {}, datetime(2026, 12, 13, tzinfo=UTC))


def jsearch(text: str, page: int = 1, country: Country = "in", remote: bool = False) -> None:
    record(JSearchQuery(text, country, "month", 30, page, remote=remote), "jsearch")


@pytest.fixture
def recorded() -> None:
    """Software Engineer, Bangalore (3 pages), AI/ML Engineer, Bangalore and Data Analyst,
    London on JSearch; Data Analyst, Bangalore on Adzuna; one unreadable file."""
    os.environ["SOURCES"] = "adzuna,jsearch"
    for page in (1, 2, 3):
        jsearch("software engineer in bangalore", page)
    jsearch("ai/ml engineer in bangalore")
    jsearch("data analyst in london", country="gb")
    record(AdzunaQuery("data analyst", "bangalore", "in", 30, 1), "adzuna")
    Path("fixtures/live/jsearch/broken.json").write_text("{not json")


def plan(variants: list[str], location: str = "bangalore") -> SearchPlan:
    return SearchPlan.model_validate(
        {"title_variants": variants, "location": location, "country_code": "in", "rationale": "r"}
    )


# ---------------------------------------------------------------------------
# Reading the recordings
# ---------------------------------------------------------------------------
@pytest.mark.usefixtures("recorded")
def test_every_recorded_search_is_listed_once_with_its_pages() -> None:
    listed = {search.request_text: search.pages for search in library()}
    assert listed == {
        "AI/ML Engineer, Bangalore": 1,
        "Data Analyst, Bangalore": 1,
        "Data Analyst, London": 1,
        "Software Engineer, Bangalore": 3,
    }


@pytest.mark.usefixtures("recorded")
def test_only_enabled_sources_are_read() -> None:
    os.environ["SOURCES"] = "adzuna"
    assert [search.request_text for search in recorded_searches()] == ["Data Analyst, Bangalore"]


def test_a_country_wide_remote_recording_reads_back_as_its_request() -> None:
    os.environ["SOURCES"] = "jsearch"
    jsearch("ai engineer intern in india", remote=True)
    (search,) = library()
    assert search.request_text == "AI Engineer Intern, remote, India"
    assert search.plan_edits() == {
        "title_variants": ["ai engineer intern"], "location": "India",
        "location_scope": "country", "country_code": "in", "remote": True, "max_days_old": 30,
    }  # fmt: skip


@pytest.mark.usefixtures("recorded")
def test_the_closest_role_comes_first_then_the_same_place_and_level() -> None:
    jsearch("ai engineer intern in india", remote=True)
    ranked = closest("AI Engineer", library(), place="Bangalore", country="in")
    assert [search.request_text for search in ranked[:2]] == [
        "AI/ML Engineer, Bangalore",  # 'ai/ml engineer' contains 'ai engineer'; same city
        "AI Engineer Intern, remote, India",
    ]
    intern = closest("AI Engineer intern", library(), place="India", country="in")
    assert intern[0].request_text == "AI Engineer Intern, remote, India"
    london = closest("Data Analyst", library(), place="London", country="gb")
    assert london[0].request_text == "Data Analyst, London"


# ---------------------------------------------------------------------------
# The plan check
# ---------------------------------------------------------------------------
@pytest.mark.usefixtures("recorded")
def test_the_plan_check_finds_a_recorded_title_per_source() -> None:
    check = check_plan(plan(["software engineer", "backend engineer"]))
    assert check is not None
    assert [line.split(":")[0] for line in check.recorded] == ["JSearch"]
    assert len(check.missing) == 3, "Adzuna has neither title; JSearch lacks the second"
    assert not check.nothing_recorded


@pytest.mark.usefixtures("recorded")
def test_a_plan_with_nothing_recorded_offers_the_closest_recordings() -> None:
    found = recordings(plan(["ai engineer"]), "AI Engineer")
    assert found is not None
    assert found["nothing_recorded"]
    assert found["alternatives"][0]["text"] == "AI/ML Engineer, Bangalore"
    assert found["alternatives"][0]["edits"]["title_variants"] == ["ai/ml engineer"]


def test_no_plan_check_when_a_source_is_live() -> None:
    os.environ.update({"SOURCES": "jsearch", "JSEARCH_MODE": "live", "JSEARCH_API_KEY": "k"})
    assert check_plan(plan(["data analyst"])) is None


@pytest.mark.usefixtures("recorded")
def test_the_cli_warns_and_prints_an_edit_line_per_recording() -> None:
    lines = recording_lines(recordings(plan(["ai engineer"]), "AI Engineer"))
    assert lines[0].startswith("  Warning: none of these searches has been recorded")
    assert "      title_variants=ai/ml engineer; location=bangalore; location_scope=city; " in (
        "\n".join(lines)
    )
    assert recording_lines(None) == []


# ---------------------------------------------------------------------------
# The stop notice: honest wording, recorded suggestions
# ---------------------------------------------------------------------------
def stopped(nothing_recorded: bool) -> ScoutState:
    request = HiringRequest(raw_text="AI Engineer, Bangalore", role="AI Engineer",
                            location="Bangalore", country_code="in")  # fmt: skip
    return {"request": request, "plan": plan(["ai engineer"]), "sources_answered": [],
            "nothing_recorded": nothing_recorded}  # fmt: skip


@pytest.mark.usefixtures("recorded")
def test_an_unrecorded_search_never_claims_the_search_ran() -> None:
    notice = build_stop_notice(stopped(nothing_recorded=True))
    assert notice.reason == "not_recorded"
    assert notice.message == (
        "This search hasn't been recorded, and live mode is off, so there is no data to "
        "analyse. Recorded searches you can replay: AI/ML Engineer, Bangalore; "
        f"{notice.example_requests[1]}."
    )
    assert "ran" not in notice.message
    assert notice.missing == [NOT_RECORDED]
    assert notice.example_requests[0] == "AI/ML Engineer, Bangalore"


@pytest.mark.usefixtures("recorded")
def test_a_capped_visitor_is_told_why_not_that_live_search_is_off() -> None:
    refused = "Today's 5 live searches on this demo are used up (the count resets at midnight UTC)."
    notice = build_stop_notice({**stopped(nothing_recorded=True), "live_refused": refused})
    assert notice.reason == "not_recorded"
    assert "live mode is off" not in notice.message
    assert notice.message.endswith(refused)
    assert notice.example_requests[0] == "AI/ML Engineer, Bangalore", "recorded searches to try"


@pytest.mark.usefixtures("recorded")
def test_empty_results_do_not_imply_a_live_call() -> None:
    notice = build_stop_notice(stopped(nothing_recorded=False))
    assert notice.reason == "no_postings"
    assert "the search ran" not in notice.message


def test_live_mode_suggestions_keep_what_was_understood() -> None:
    os.environ.update({"SOURCES": "jsearch", "JSEARCH_MODE": "live", "JSEARCH_API_KEY": "k"})
    notice = build_stop_notice(stopped(nothing_recorded=False))
    assert notice.example_requests == ["AI Engineer, India", "AI Engineer, Bangalore"]
