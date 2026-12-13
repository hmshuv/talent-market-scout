"""Visitor caps on live mode (sources/public.py), enforced in the guarded client.

Every cap is checked with a fake clock and a real sqlite ledger in a temp folder: runs per
UTC day, runs per IP per hour, pages per run, the JSearch reserve, and Adzuna never live.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from tenacity import wait_none

from scout.config import (
    AdzunaSettings,
    ConfigError,
    JSearchSettings,
    PublicLiveSettings,
    get_public_live_settings,
)
from scout.sources.adzuna import AdzunaClient, AdzunaQuery
from scout.sources.guarded import search_postings, web_mode
from scout.sources.jsearch import SEARCH_URL, JSearchClient, JSearchQuery
from scout.sources.public import PermitLedger, PublicLive, admit_live_run, get_public_live
from scout.sources.store import FixtureStore, ResponseCache
from tests.test_sources import KEY, full_page, job, query

CAPS = PublicLiveSettings()  # the defaults: 5 a day, 1 per IP per hour, 3 pages, jsearch only
NOON = datetime(2026, 12, 13, 12, 0, tzinfo=UTC)


class Clock:
    def __init__(self, now: datetime = NOON) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def ledger(tmp_path: Path, clock: Clock) -> PermitLedger:
    return PermitLedger(tmp_path / "public.sqlite", clock=clock)


@pytest.fixture
def router() -> Iterator[Any]:
    with respx.mock(assert_all_mocked=True, assert_all_called=False) as mock:
        yield mock


# ---------------------------------------------------------------------------
# The ledger: runs per day and per IP per hour
# ---------------------------------------------------------------------------
def test_one_live_run_per_visitor_per_hour(ledger: PermitLedger, clock: Clock) -> None:
    assert ledger.admit("run-1", "1.2.3.4", CAPS) is None
    refusal = ledger.admit("run-2", "1.2.3.4", CAPS)
    assert refusal is not None
    assert refusal.reason == "per_ip"
    assert "1 live search per visitor per hour" in refusal.message
    assert ledger.admit("run-3", "5.6.7.8", CAPS) is None, "another visitor is not affected"
    clock.now += timedelta(minutes=61)
    assert ledger.admit("run-4", "1.2.3.4", CAPS) is None


def test_five_live_runs_a_day_reset_at_midnight_utc(ledger: PermitLedger, clock: Clock) -> None:
    for n in range(5):
        assert ledger.admit(f"run-{n}", f"10.0.0.{n}", CAPS) is None
    refusal = ledger.admit("run-6", "10.0.0.9", CAPS)
    assert refusal is not None
    assert (refusal.reason, ledger.runs_today()) == ("daily", 5)
    assert "resets at midnight UTC" in refusal.message
    clock.now = NOON.replace(hour=23, minute=59)
    assert ledger.admit("run-7", "10.0.0.9", CAPS) is not None, "still the same UTC day"
    clock.now = NOON + timedelta(hours=12)
    assert ledger.admit("run-8", "10.0.0.9", CAPS) is None


def test_a_permit_belongs_to_its_run_and_survives_a_new_ledger(
    ledger: PermitLedger, tmp_path: Path, clock: Clock
) -> None:
    ledger.admit("run-1", "1.2.3.4", CAPS)
    reopened = PermitLedger(tmp_path / "public.sqlite", clock=clock)
    assert reopened.has_permit("run-1")
    assert not reopened.has_permit("run-2")


def test_a_refused_run_gets_no_permit(ledger: PermitLedger) -> None:
    ledger.admit("run-1", "1.2.3.4", CAPS)
    ledger.admit("run-2", "1.2.3.4", CAPS)
    assert not ledger.has_permit("run-2")


# ---------------------------------------------------------------------------
# The guarded client: permits, pages per run, the reserve, Adzuna never live
# ---------------------------------------------------------------------------
def jsearch(tmp_path: Path, public: PublicLive | None, budget: int = 150) -> JSearchClient:
    settings = JSearchSettings(
        jsearch_mode="live", jsearch_api_key=KEY, jsearch_call_budget=budget,
        jsearch_reserved_credits=60,
    )  # fmt: skip
    cache = ResponseCache(tmp_path / "jsearch.sqlite", label="JSearch", window="month")
    return JSearchClient(
        settings, cache=cache, fixtures=FixtureStore(tmp_path / "fixtures"),
        http=httpx.Client(), wait=wait_none(), public=public,
    )  # fmt: skip


def caps(ledger: PermitLedger) -> PublicLive:
    return PublicLive(sources=frozenset({"jsearch"}), max_pages_per_run=3, ledger=ledger)


def test_a_run_without_a_permit_makes_no_live_call(
    router: Any, tmp_path: Path, ledger: PermitLedger
) -> None:
    route = router.get(SEARCH_URL).mock(return_value=full_page(1, "c2"))
    result = search_postings(jsearch(tmp_path, caps(ledger)), query())
    assert (route.call_count, result.live_calls, result.postings) == (0, 0, [])
    assert any("no live permit" in warning for warning in result.warnings)


def test_a_permitted_run_gets_at_most_three_pages(
    router: Any, tmp_path: Path, ledger: PermitLedger
) -> None:
    router.get(SEARCH_URL).mock(side_effect=[full_page(n * 10, f"c{n}") for n in range(1, 9)])
    ledger.admit("run-1", "1.2.3.4", CAPS)
    result = search_postings(jsearch(tmp_path, caps(ledger)), query())
    assert result.live_calls == 3, "PUBLIC_LIVE_MAX_PAGES_PER_RUN, under JSearch's own 5"
    assert any("per-run call cap reached (3/3)" in warning for warning in result.warnings)


def test_a_visitor_never_spends_the_reserved_credits(
    router: Any, tmp_path: Path, ledger: PermitLedger
) -> None:
    """Budget 61 with 60 reserved: a visitor's run gets 1 call; the owner gets more."""
    router.get(SEARCH_URL).mock(side_effect=[full_page(n * 10, f"c{n}") for n in range(1, 9)])
    ledger.admit("run-1", "1.2.3.4", CAPS)
    visitor = jsearch(tmp_path, caps(ledger), budget=61)
    assert (visitor.budget, visitor.live_calls_left("run-1")) == (1, 1)
    assert search_postings(visitor, query()).live_calls == 1
    owner = jsearch(tmp_path, None, budget=61)
    assert owner.live_calls_left("run-1") == 5 - 1, "the owner's per-run cap, reserve included"


def test_adzuna_is_never_live_for_a_visitor_even_with_a_permit(
    tmp_path: Path, ledger: PermitLedger
) -> None:
    settings = AdzunaSettings(
        adzuna_mode="live", adzuna_app_id="id", adzuna_app_key="key"
    )  # fmt: skip
    client = AdzunaClient(
        settings, cache=ResponseCache(tmp_path / "adzuna.sqlite", label="Adzuna"),
        fixtures=FixtureStore(tmp_path / "fixtures"), public=caps(ledger),
    )  # fmt: skip
    ledger.admit("run-1", "1.2.3.4", CAPS)
    blocker = client.live_call_blocker("run-1")
    assert blocker == "Adzuna is never called live on the public app; recorded data only."
    page = client.fetch_page(AdzunaQuery("data analyst", "bangalore", "in", 30, 1), "run-1")
    assert (page.served, page.body) == ("none", None)


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
def test_adzuna_in_public_live_sources_is_a_config_error() -> None:
    os.environ["PUBLIC_LIVE_SOURCES"] = "jsearch,adzuna"
    with pytest.raises(ConfigError, match="may not include adzuna"):
        get_public_live_settings()


def test_owner_mode_lifts_every_cap() -> None:
    os.environ["OWNER_MODE"] = "true"
    assert get_public_live() is None
    assert admit_live_run("run-1", "1.2.3.4") is None
    assert admit_live_run("run-2", "1.2.3.4") is None


def test_without_owner_mode_a_visitor_is_capped() -> None:
    assert admit_live_run("run-1", "1.2.3.4") is None
    refused = admit_live_run("run-2", "1.2.3.4")
    assert refused is not None
    assert refused.reason == "per_ip"


def test_a_visitor_without_a_permit_is_served_the_recording(
    router: Any, tmp_path: Path, ledger: PermitLedger
) -> None:
    route = router.get(SEARCH_URL).mock(return_value=full_page(1, None))
    client = jsearch(tmp_path, caps(ledger))
    first = JSearchQuery("data analyst in bangalore", "in", "month", 30, 1)
    body = {"status": "OK", "data": {"jobs": [job(1)], "cursor": None}}
    client.fixtures.save(first.key, first.as_record(), body, NOON)
    page = client.fetch_page(first, "visitor-run")
    assert (page.served, route.call_count) == ("fixture", 0)
    assert page.warning == "This run has no live permit, so JSearch served recorded data only."


def test_a_replay_miss_is_unrecorded_not_a_failed_search(tmp_path: Path) -> None:
    client = JSearchClient(
        JSearchSettings(jsearch_mode="replay"),
        cache=ResponseCache(tmp_path / "jsearch.sqlite", label="JSearch", window="month"),
        fixtures=FixtureStore(tmp_path / "fixtures"),
    )
    result = search_postings(client, query())
    assert (result.unrecorded, result.answered, result.live_calls) == (True, False, 0)
    assert result.queries_run == [
        "'data analyst in bangalore' (in, month) page 1: 0 postings [unrecorded]"
    ]


# ---------------------------------------------------------------------------
# The web app's live runs: a real recording first, a live call only for a new search
# ---------------------------------------------------------------------------
@pytest.fixture
def web_live() -> Iterator[None]:
    token = web_mode.set("live")
    yield
    web_mode.reset(token)


RECORDED = JSearchQuery("data analyst in bangalore", "in", "month", 30, 1)
BODY = {"status": "OK", "data": {"jobs": [job(1)], "cursor": None}}


def test_a_web_live_run_serves_a_recorded_search_without_a_call(
    router: Any, tmp_path: Path, web_live: None
) -> None:
    route = router.get(SEARCH_URL).mock(return_value=full_page(1, None))
    client = jsearch(tmp_path, None)
    client.fixtures.save(RECORDED.key, RECORDED.as_record(), BODY, NOON)
    assert client.available_offline(RECORDED)
    page = client.fetch_page(RECORDED, "run-1")
    assert (page.served, route.call_count) == ("fixture", 0)


def test_a_web_live_run_calls_the_api_for_a_new_search(
    router: Any, tmp_path: Path, web_live: None
) -> None:
    route = router.get(SEARCH_URL).mock(return_value=full_page(1, None))
    page = jsearch(tmp_path, None).fetch_page(RECORDED, "run-1")
    assert (page.served, route.call_count) == ("live", 1)


def test_a_synthetic_fixture_never_stands_in_for_a_live_call(
    router: Any, tmp_path: Path, web_live: None
) -> None:
    """Only real recordings beat a call: the committed synthetic data is for replay."""
    route = router.get(SEARCH_URL).mock(return_value=full_page(1, None))
    client = jsearch(tmp_path, None)
    synthetic = FixtureStore(tmp_path / "synthetic")
    synthetic.save(RECORDED.key, RECORDED.as_record(), BODY, NOON)
    client.fixtures = FixtureStore(tmp_path / "fixtures", fallbacks=[tmp_path / "synthetic"])
    assert not client.available_offline(RECORDED)
    assert client.fetch_page(RECORDED, "run-1").served == "live"
    assert route.call_count == 1


def test_an_unreadable_recording_falls_through_to_the_api(
    router: Any, tmp_path: Path, web_live: None
) -> None:
    route = router.get(SEARCH_URL).mock(return_value=full_page(1, None))
    client = jsearch(tmp_path, None)
    path = client.fixtures.path_for(RECORDED.key)
    path.parent.mkdir(parents=True)
    path.write_text("{not json")
    assert client.fetch_page(RECORDED, "run-1").served == "live"
    assert route.call_count == 1


def test_the_cli_live_mode_still_records_rather_than_replays(router: Any, tmp_path: Path) -> None:
    """Outside the web app, live means call (and record): a recording is not reused."""
    route = router.get(SEARCH_URL).mock(return_value=full_page(1, None))
    client = jsearch(tmp_path, None)
    client.fixtures.save(RECORDED.key, RECORDED.as_record(), BODY, NOON)
    assert client.fetch_page(RECORDED, "run-1").served == "live"
    assert route.call_count == 1


def test_a_recorded_search_never_pages_on_live(router: Any, tmp_path: Path, web_live: None) -> None:
    """Pune, 13 Dec 2026: the recorded pages were served, then 5 live pages followed them up
    to the posting target. A recorded variant now stops where its recording ends."""
    route = router.get(SEARCH_URL).mock(return_value=full_page(11, "c2"))
    client = jsearch(tmp_path, None)
    paged = {"status": "OK", "data": {"jobs": [job(n) for n in range(1, 11)], "cursor": "c1"}}
    client.fixtures.save(RECORDED.key, RECORDED.as_record(), paged, NOON)
    result = search_postings(client, query())
    assert (route.call_count, result.live_calls, len(result.postings)) == (0, 0, 10)


def test_a_new_title_in_a_recorded_search_still_goes_live(
    router: Any, tmp_path: Path, web_live: None
) -> None:
    route = router.get(SEARCH_URL).mock(return_value=full_page(11, None))
    client = jsearch(tmp_path, None)
    client.fixtures.save(RECORDED.key, RECORDED.as_record(), BODY, NOON)
    result = search_postings(client, query(("data analyst", "business analyst")))
    assert (route.call_count, result.live_calls) == (1, 1), "only the unrecorded title"
