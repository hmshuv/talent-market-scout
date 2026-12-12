"""Tests for the Adzuna client, its guards (mode, cache, budget) and the paging strategy.

The network is mocked with respx in assert_all_mocked mode: any request a test did not
expect fails the test instead of reaching Adzuna.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from tenacity import wait_none

from scout import budget_cli
from scout.config import AdzunaSettings
from scout.sources import adzuna, search
from scout.sources.adzuna import (
    RESULTS_PER_PAGE,
    AdzunaClient,
    AdzunaQuery,
    AdzunaSource,
    parse_posting,
)
from scout.sources.base import SearchQuery
from scout.sources.guarded import search_postings
from scout.sources.search import search_jobs
from scout.sources.store import FixtureStore, ResponseCache

APP_ID = "app-id-5f3a91"
APP_KEY = "app-key-9c0e44d1b2"
HOST = "api.adzuna.com"
RUN = "run-1"


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------
def raw_posting(posting_id: str) -> dict[str, Any]:
    return {
        "id": posting_id,
        "title": "<strong>Data</strong> Analyst &amp; BI",
        "company": {"display_name": "Acme"},
        "location": {"display_name": "Bangalore, Karnataka"},
        "description": "SQL, <strong>Power BI</strong> and Excel.",
        "created": "2026-12-01T09:30:00Z",
        "salary_min": 600000,
        "salary_max": 900000,
        "salary_is_predicted": "0",
        "contract_time": "full_time",
        # Adzuna echoes the app id in tracking parameters: it must never reach disk.
        "redirect_url": f"https://www.adzuna.in/land/ad/{posting_id}?utm_source={APP_ID}&v=1",
    }


def body(n: int, prefix: str = "p", count: int | None = None) -> dict[str, Any]:
    results = [raw_posting(f"{prefix}{i}") for i in range(n)]
    return {"count": n if count is None else count, "results": results}


def ok(n: int, prefix: str = "p") -> httpx.Response:
    return httpx.Response(200, json=body(n, prefix))


def query(what: str = "data analyst", page: int = 1) -> AdzunaQuery:
    return AdzunaQuery(what, "Bangalore", "in", 30, page)


def path(page: int = 1, country: str = "in") -> str:
    return f"/v1/api/jobs/{country}/search/{page}"


class Clock:
    def __init__(self) -> None:
        self.now = 1_800_000_000.0

    def __call__(self) -> float:
        return self.now


MakeClient = Callable[..., AdzunaClient]


@pytest.fixture
def router() -> Iterator[respx.MockRouter]:
    with respx.mock(assert_all_called=False, assert_all_mocked=True) as mock:
        yield mock


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def make_client(tmp_path: Path, clock: Clock) -> MakeClient:
    """Clients share one cache db and fixture dir per test, like separate runs on one machine."""

    def make(
        mode: str = "live", budget: int = 25, per_run: int = 6, ttl_hours: float = 168
    ) -> AdzunaClient:
        keys = {"adzuna_app_id": APP_ID, "adzuna_app_key": APP_KEY} if mode == "live" else {}
        settings = AdzunaSettings(
            adzuna_mode=mode,
            adzuna_call_budget=budget,
            adzuna_max_calls_per_run=per_run,
            adzuna_cache_ttl_hours=ttl_hours,
            **keys,
        )
        return AdzunaClient(
            settings,
            cache=ResponseCache(tmp_path / "adzuna.sqlite", clock=clock),
            fixtures=FixtureStore(tmp_path / "fixtures"),
            http=httpx.Client(),
            wait=wait_none(),
        )

    return make


def q(variants: list[str], target: int, run_id: str, days: int = 30) -> SearchQuery:
    """A Bangalore search for the paging strategy."""
    return SearchQuery(tuple(variants), "Bangalore", "in", days, target, run_id)


def used(client: AdzunaClient) -> int:
    return client.cache.budget_status(client.settings.adzuna_call_budget).used


# ---------------------------------------------------------------------------
# Call budget and per-run cap
# ---------------------------------------------------------------------------
def test_live_call_is_recorded_and_remaining_budget_logged(
    router: respx.MockRouter, make_client: MakeClient, caplog: pytest.LogCaptureFixture
) -> None:
    router.get(host=HOST, path=path(1)).mock(return_value=ok(3))
    client = make_client()
    with caplog.at_level(logging.INFO, logger="scout.sources.guarded"):
        page = client.fetch_page(query(), RUN)
    assert (page.served, len(page.body["results"])) == ("live", 3)
    assert used(client) == 1
    assert any("1/25" in m and "24 remaining" in m for m in caplog.messages)


def test_budget_reached_makes_no_call_and_returns_a_warning(
    router: respx.MockRouter, make_client: MakeClient
) -> None:
    route = router.get(host=HOST, path=path(1)).mock(return_value=ok(3))
    client = make_client(budget=2)
    for i in range(2):  # an earlier run already spent the budget
        client.cache.reserve_call(run_id="old", key=f"k{i}", query={}, budget=2, per_run_cap=6)
    page = client.fetch_page(query(), RUN)
    assert route.call_count == 0
    assert (page.served, page.body) == ("none", None)
    assert page.warning == "Adzuna call budget reached (2/2). Using cached data only."
    assert used(client) == 2


def test_budget_reached_serves_an_expired_cached_copy(
    router: respx.MockRouter, make_client: MakeClient, clock: Clock
) -> None:
    router.get(host=HOST, path=path(1)).mock(return_value=ok(4))
    client = make_client(budget=1, ttl_hours=1)
    client.fetch_page(query(), RUN)
    clock.now += 2 * 3600  # cache expired, and the budget is spent
    page = client.fetch_page(query(), "run-2")
    assert (page.served, len(page.body["results"])) == ("stale-cache", 4)
    assert page.warning is not None
    assert page.warning.startswith("Adzuna call budget reached (1/1)")
    assert "Served a cached copy" in page.warning


def test_per_run_cap_blocks_further_calls_in_that_run_only(
    router: respx.MockRouter, make_client: MakeClient
) -> None:
    route = router.get(host=HOST, path=path(1)).mock(return_value=ok(1))
    client = make_client(per_run=2)
    for what in ("a", "b"):
        assert client.fetch_page(query(what), RUN).served == "live"
    blocked = client.fetch_page(query("c"), RUN)
    assert route.call_count == 2
    assert blocked.warning is not None
    assert blocked.warning.startswith("Adzuna per-run call cap reached (2/2)")
    assert client.fetch_page(query("c"), "next-run").served == "live"


def test_ledger_survives_a_new_client(router: respx.MockRouter, make_client: MakeClient) -> None:
    router.get(host=HOST, path=path(1)).mock(return_value=ok(1))
    make_client().fetch_page(query(), RUN)
    assert used(make_client()) == 1


def test_retries_count_against_the_cap_and_stop_at_it(
    router: respx.MockRouter, make_client: MakeClient
) -> None:
    """A run of 503s must not spend calls beyond the cap: every attempt is a live call."""
    route = router.get(host=HOST, path=path(1)).mock(
        side_effect=[httpx.Response(503), httpx.Response(503), ok(1)]
    )
    client = make_client(per_run=2)
    page = client.fetch_page(query(), RUN)
    assert route.call_count == 2
    assert used(client) == 2
    assert page.warning is not None
    assert "per-run call cap reached (2/2)" in page.warning


# ---------------------------------------------------------------------------
# Replay and live fixtures
# ---------------------------------------------------------------------------
def test_replay_serves_a_fixture_without_network_or_budget(
    router: respx.MockRouter, make_client: MakeClient
) -> None:
    replay = make_client(mode="replay")
    replay.fixtures.save(query().key, query().as_record(), body(5), when=_when())
    page = replay.fetch_page(query(), RUN)
    assert (page.served, len(page.body["results"])) == ("fixture", 5)
    assert len(router.calls) == 0
    assert used(replay) == 0


def test_replay_miss_returns_a_clear_error_not_a_call(
    router: respx.MockRouter, make_client: MakeClient
) -> None:
    page = make_client(mode="replay").fetch_page(query(), RUN)
    assert (page.served, page.body) == ("unrecorded", None)
    assert page.warning is not None
    assert "No replay fixture for Adzuna 'data analyst' in bangalore (in) page 1" in page.warning
    assert "ADZUNA_MODE=live" in page.warning
    assert len(router.calls) == 0


@pytest.mark.parametrize("content", ["{not json", '{"response": [1, 2]}', '{"query": {}}'])
def test_replay_with_a_corrupt_fixture_returns_an_error(
    make_client: MakeClient, content: str
) -> None:
    replay = make_client(mode="replay")
    replay.fixtures.directory.mkdir(parents=True)
    replay.fixtures.path_for(query().key).write_text(content)
    page = replay.fetch_page(query(), RUN)
    assert page.body is None
    assert page.warning is not None
    assert "fixture" in page.warning.lower() or "unexpected response" in page.warning


def test_live_mode_writes_a_fixture_with_no_keys_in_it(
    router: respx.MockRouter, make_client: MakeClient, tmp_path: Path
) -> None:
    router.get(host=HOST, path=path(1)).mock(return_value=ok(2))
    client = make_client()
    client.fetch_page(query(), RUN)
    fixture = client.fixtures.path_for(query().key)
    text = fixture.read_text()
    assert fixture.name == f"{query().key}.json"
    assert APP_ID not in text
    assert APP_KEY not in text
    assert "utm_source=REDACTED" in text
    assert '"app_id"' not in text
    assert '"app_key"' not in text
    for stored in tmp_path.glob("adzuna.sqlite*"):
        assert APP_ID.encode() not in stored.read_bytes()
    assert make_client(mode="replay").fetch_page(query(), RUN).served == "fixture"


def test_query_key_is_stable_and_normalised() -> None:
    same = AdzunaQuery("  Data   Analyst ", "BANGALORE", "in", 30, 1)
    assert same.key == query().key
    assert query(page=2).key != query().key
    assert AdzunaQuery("data analyst", "Bangalore", "in", 60, 1).key != query().key


def test_live_request_sends_credentials_and_50_results_per_page(
    router: respx.MockRouter, make_client: MakeClient
) -> None:
    route = router.get(host=HOST, path=path(1)).mock(return_value=ok(1))
    make_client().fetch_page(query(), RUN)
    params = route.calls.last.request.url.params
    assert params["results_per_page"] == str(RESULTS_PER_PAGE) == "50"
    assert (params["app_id"], params["app_key"]) == (APP_ID, APP_KEY)
    assert (params["what"], params["where"], params["max_days_old"]) == (
        "data analyst",
        "bangalore",
        "30",
    )


def test_keys_never_appear_in_http_logs(
    router: respx.MockRouter, make_client: MakeClient, caplog: pytest.LogCaptureFixture
) -> None:
    """httpx logs request URLs at INFO; Adzuna's keys are URL parameters."""
    router.get(host=HOST, path=path(1)).mock(return_value=ok(1))
    client = make_client()
    with caplog.at_level(logging.DEBUG):
        client.fetch_page(query(), RUN)
    http_lines = [r.getMessage() for r in caplog.records if r.name.startswith("httpx")]
    assert any("search/1" in line for line in http_lines), "expected httpx to log the request"
    logged = "\n".join(r.getMessage() for r in caplog.records)
    assert APP_ID not in logged
    assert APP_KEY not in logged


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------
def test_cache_hit_costs_no_call(router: respx.MockRouter, make_client: MakeClient) -> None:
    route = router.get(host=HOST, path=path(1)).mock(return_value=ok(2))
    client = make_client()
    client.fetch_page(query(), RUN)
    again = client.fetch_page(query(), "another-run")
    assert (again.served, route.call_count, used(client)) == ("cache", 1, 1)


def test_expired_cache_allows_a_new_call(
    router: respx.MockRouter, make_client: MakeClient, clock: Clock
) -> None:
    route = router.get(host=HOST, path=path(1)).mock(return_value=ok(2))
    client = make_client(ttl_hours=168)
    client.fetch_page(query(), RUN)
    clock.now += 169 * 3600
    assert client.fetch_page(query(), RUN).served == "live"
    assert route.call_count == 2


# ---------------------------------------------------------------------------
# Failures become warnings
# ---------------------------------------------------------------------------
def test_transient_errors_are_retried_then_succeed(
    router: respx.MockRouter, make_client: MakeClient
) -> None:
    route = router.get(host=HOST, path=path(1)).mock(
        side_effect=[httpx.Response(429), httpx.Response(503), ok(2)]
    )
    client = make_client()
    page = client.fetch_page(query(), RUN)
    assert (page.served, page.warning, route.call_count, used(client)) == ("live", None, 3, 3)


@pytest.mark.parametrize(
    "failure",
    [httpx.Response(503), httpx.Response(429), httpx.ConnectTimeout("timed out")],
    ids=["5xx", "rate-limit", "timeout"],
)
def test_persistent_failure_is_a_warning_after_three_tries(
    router: respx.MockRouter, make_client: MakeClient, failure: Any
) -> None:
    route = router.get(host=HOST, path=path(1)).mock(side_effect=[failure] * 3)
    page = make_client().fetch_page(query(), RUN)
    assert route.call_count == 3
    assert page.body is None
    assert page.warning is not None
    assert "failed after 3 tries" in page.warning


def test_bad_credentials_are_not_retried(router: respx.MockRouter, make_client: MakeClient) -> None:
    route = router.get(host=HOST, path=path(1)).mock(return_value=httpx.Response(401))
    page = make_client().fetch_page(query(), RUN)
    assert route.call_count == 1
    assert page.warning is not None
    assert "Check ADZUNA_APP_ID and ADZUNA_APP_KEY" in page.warning


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (httpx.Response(200, text="<html>maintenance</html>"), "not valid JSON"),
        (httpx.Response(200, json={"exception": "x"}), "unexpected response"),
        (httpx.Response(200, json={"results": "none"}), "unexpected response"),
    ],
)
def test_malformed_responses_are_warnings_and_not_cached(
    router: respx.MockRouter, make_client: MakeClient, response: httpx.Response, message: str
) -> None:
    router.get(host=HOST, path=path(1)).mock(return_value=response)
    client = make_client()
    page = client.fetch_page(query(), RUN)
    assert page.body is None
    assert page.warning is not None
    assert message in page.warning
    assert client.cache.get(query().key, max_age_s=None) is None
    assert not client.fixtures.exists(query().key)


def test_empty_results_are_valid(router: respx.MockRouter, make_client: MakeClient) -> None:
    router.get(host=HOST, path=path(1)).mock(return_value=ok(0))
    result = search_postings(make_client(), q(["rare role"], 100, RUN))
    assert (result.postings, result.warnings, result.total_available) == ([], [], {"rare role": 0})


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------
def test_parse_posting_strips_html_and_maps_fields() -> None:
    posting = parse_posting(raw_posting("42"), "data analyst")
    assert posting.id == "42"
    assert posting.title == "Data Analyst & BI"
    assert posting.description == "SQL, Power BI and Excel."
    assert (posting.company, posting.location) == ("Acme", "Bangalore, Karnataka")
    assert (posting.salary_min, posting.salary_is_predicted) == (600000.0, False)
    assert posting.matched_query == "data analyst"


def test_malformed_postings_are_skipped_with_a_warning(
    router: respx.MockRouter, make_client: MakeClient
) -> None:
    payload = body(2)
    payload["results"] += [
        {"title": "no id"},
        "not a dict",
        {"id": "9", "title": None},
        {"id": None, "title": "Analyst"},
        {"id": "10", "title": "<b></b>"},
    ]
    router.get(host=HOST, path=path(1)).mock(return_value=httpx.Response(200, json=payload))
    result = search_postings(make_client(), q(["data analyst"], 100, RUN))
    assert len(result.postings) == 2
    assert any("Skipped 5 malformed posting(s)" in w for w in result.warnings)


# ---------------------------------------------------------------------------
# Paging strategy
# ---------------------------------------------------------------------------
def _route_variants(router: respx.MockRouter, pages: dict[tuple[str, int], int]) -> respx.Route:
    """One route answering (what, page) -> n postings, ids unique per variant and page."""

    def respond(request: httpx.Request) -> httpx.Response:
        what = request.url.params["what"]
        page = int(request.url.path.rsplit("/", 1)[1])
        return ok(pages[(what, page)], prefix=f"{what}-{page}-")

    return router.get(host=HOST, path__regex=r"/v1/api/jobs/in/search/\d+").mock(
        side_effect=respond
    )


def test_page_two_only_for_full_variants_while_under_target(
    router: respx.MockRouter, make_client: MakeClient
) -> None:
    route = _route_variants(router, {("a", 1): 50, ("b", 1): 20, ("a", 2): 30})
    result = search_postings(make_client(), q(["a", "b"], 100, RUN))
    requested = [(c.request.url.params["what"], c.request.url.path[-1]) for c in route.calls]
    assert requested == [("a", "1"), ("b", "1"), ("a", "2")]
    assert (len(result.postings), result.live_calls, result.warnings) == (100, 3, [])


def test_no_page_two_once_the_target_is_met(
    router: respx.MockRouter, make_client: MakeClient
) -> None:
    route = _route_variants(router, {("a", 1): 50, ("b", 1): 50})
    result = search_postings(make_client(), q(["a", "b"], 100, RUN))
    assert (route.call_count, len(result.postings)) == (2, 100)


def test_three_full_variants_use_exactly_the_default_cap(
    router: respx.MockRouter, make_client: MakeClient
) -> None:
    pages = {(w, p): 50 for w in "abc" for p in (1, 2)}
    route = _route_variants(router, pages)
    result = search_postings(make_client(), q(["a", "b", "c"], 500, RUN))
    assert (route.call_count, result.live_calls, result.warnings) == (6, 6, [])


def test_page_two_is_skipped_with_a_warning_when_the_cap_is_spent(
    router: respx.MockRouter, make_client: MakeClient
) -> None:
    route = _route_variants(router, {("a", 1): 50})
    result = search_postings(make_client(per_run=1), q(["a"], 100, RUN))
    assert route.call_count == 1
    assert result.warnings == [
        "Skipped 'a' in bangalore (in) page 2: Adzuna per-run call cap reached (1/1). "
        "Using cached data only for the rest of this run."
    ]


def test_cached_page_two_is_used_even_when_the_cap_is_spent(
    router: respx.MockRouter, make_client: MakeClient
) -> None:
    _route_variants(router, {("a", 1): 50, ("a", 2): 10})
    search_postings(make_client(), q(["a"], 100, "earlier-run"))
    result = search_postings(make_client(per_run=0), q(["a"], 100, RUN))
    assert (len(result.postings), result.live_calls, result.warnings) == (60, 0, [])


def test_replay_skips_an_unrecorded_page_two_with_a_warning(make_client: MakeClient) -> None:
    replay = make_client(mode="replay")
    first = AdzunaQuery("a", "Bangalore", "in", 30, 1)
    replay.fixtures.save(first.key, first.as_record(), body(50), when=_when())
    result = search_postings(replay, q(["a"], 100, RUN))
    assert len(result.postings) == 50
    assert result.warnings == [
        "Skipped 'a' in bangalore (in) page 2: ADZUNA_MODE=replay never calls the API."
    ]


def test_postings_found_by_two_variants_are_counted_once(
    router: respx.MockRouter, make_client: MakeClient
) -> None:
    router.get(host=HOST, path=path(1)).mock(side_effect=[ok(10, "x"), ok(10, "x")])
    result = search_postings(make_client(), q(["a", "b"], 100, RUN))
    assert len(result.postings) == 10
    assert {p.matched_query for p in result.postings} == {"a"}


# ---------------------------------------------------------------------------
# Tool and budget command
# ---------------------------------------------------------------------------
def test_search_jobs_tool_hides_run_id_from_the_llm_schema(
    router: respx.MockRouter, make_client: MakeClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    router.get(host=HOST, path=path(1)).mock(return_value=ok(3))
    client = make_client()
    monkeypatch.setenv("SOURCES", "adzuna")
    monkeypatch.setitem(search.FACTORIES, "adzuna", lambda: AdzunaSource(client))
    assert "run_id" not in search_jobs.tool_call_schema.model_json_schema()["properties"]
    args = {"title_variants": ["data analyst"], "location": "Bangalore", "country": "in"}
    result = search_jobs.invoke({**args, "run_id": "thread-7"})
    assert (len(result.postings), result.answered) == (3, ["Adzuna"])
    assert client.cache.run_calls("thread-7") == 1


def test_budget_command_prints_used_and_remaining(capsys: pytest.CaptureFixture[str]) -> None:
    cache = ResponseCache(adzuna.CACHE_PATH)  # relative path: inside the test's tmp cwd
    record = query().as_record()
    for _ in range(3):
        cache.reserve_call(run_id=RUN, key="k", query=record, budget=25, per_run_cap=6)
    assert budget_cli.main() == 0
    out = capsys.readouterr().out
    assert "Adzuna calls used: 3 of 25 (22 remaining)" in out
    assert "Mode: replay | per-run cap: 6 | cache TTL: 168h" in out
    assert "'data analyst' in bangalore (in) page 1" in out


def test_budget_command_on_a_fresh_machine(capsys: pytest.CaptureFixture[str]) -> None:
    assert budget_cli.main() == 0
    assert "Adzuna calls used: 0 of 25 (25 remaining)" in capsys.readouterr().out


def test_budget_command_reports_config_problems(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("ADZUNA_CALL_BUDGET", "lots")
    assert budget_cli.main() == 2
    assert "ADZUNA_CALL_BUDGET:" in capsys.readouterr().err


def _when() -> Any:
    from datetime import UTC, datetime

    return datetime(2026, 12, 12, tzinfo=UTC)


# ---------------------------------------------------------------------------
# Search scope and the remote filter
# ---------------------------------------------------------------------------
def test_a_country_wide_search_sends_no_where(
    router: respx.MockRouter, make_client: MakeClient
) -> None:
    route = router.get(host=HOST, path=path(1)).mock(return_value=ok(3))
    query = SearchQuery(("ai engineer intern",), "India", "in", 30, 50, "r1", scope="country")
    search_postings(make_client(), query)
    params = dict(route.calls.last.request.url.params)
    assert "where" not in params, "no 'where' is Adzuna's whole country"
    assert params["what"] == "ai engineer intern"


def test_a_remote_search_puts_remote_in_what(
    router: respx.MockRouter, make_client: MakeClient
) -> None:
    route = router.get(host=HOST, path=path(1)).mock(return_value=ok(3))
    query = SearchQuery(("data analyst",), "Pune", "in", 30, 50, "r1", remote=True)
    result = search_postings(make_client(), query)
    params = dict(route.calls.last.request.url.params)
    assert (params["what"], params["where"]) == ("data analyst remote", "pune")
    assert all(p.matched_query == "data analyst" for p in result.postings), "variant, not what"


def test_a_city_search_keeps_its_cache_key() -> None:
    """Recorded fixtures replay only if a city search's key is unchanged by the new fields."""
    assert query().as_record() == {
        "country": "in", "page": 1, "what": "data analyst", "where": "bangalore",
        "results_per_page": 50, "max_days_old": 30, "sort_by": "relevance",
        "content-type": "application/json",
    }  # fmt: skip
    assert AdzunaQuery("x", "", "in", 30, 1).describe() == "'x' country-wide (in) page 1"


def test_agent_trace_accounts_for_each_attempt(router, make_client, install_models, monkeypatch):
    """One transient failure plus success costs two credits, even in a single tool call."""
    from scout import cli
    from scout.durable import durable_graph
    from tests.test_graph import CLEAR, EXTRACTION, PLAN
    from tests.test_graph import search as call

    client = make_client()
    monkeypatch.setitem(search.FACTORIES, "adzuna", lambda: AdzunaSource(client))
    router.get(host=HOST, path=path(1)).mock(side_effect=[httpx.Response(429), ok(35)])
    install_models([{}, CLEAR, PLAN, call(title_variants=["data analyst"]), *EXTRACTION])
    state = cli.run(durable_graph(), "Data Analyst, Bangalore", lambda _: "")
    data = (Path(state["output_dir"]) / "trace.json").read_text()
    assert APP_ID not in data
    assert APP_KEY not in data
    rows = json.loads(data)
    assert sum(row.get("credits", 0) for row in rows) == used(client) == 2
    assert len([row for row in rows if row["event"] == "retry"]) == 2
    assert any(row.get("served") == "live" for row in rows)
