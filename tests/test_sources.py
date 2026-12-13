"""Job sources: JSearch behind the guards, merging sources, and cross-source dedupe.

Every HTTP call is mocked (respx with assert_all_mocked): an unmocked URL, such as JSearch's
salary endpoints, fails the test.
"""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
import respx
from tenacity import wait_none

from scout import budget_cli
from scout.analysis.salary import pay_metrics
from scout.config import (
    ConfigError,
    JSearchSettings,
    SourceName,
    get_jsearch_settings,
    get_source_settings,
)
from scout.prompts.analyse_batch import build_extraction_messages
from scout.schemas import BatchExtraction, Posting, PostingExtraction, verify_extraction
from scout.sources import jsearch as jsearch_module
from scout.sources import search
from scout.sources.base import SearchQuery, SourceResult
from scout.sources.dedupe import remove_cross_source_duplicates
from scout.sources.guarded import search_postings
from scout.sources.jsearch import (
    SEARCH_URL,
    JSearchClient,
    JSearchQuery,
    date_posted,
    parse_job,
    posting_id,
)
from scout.sources.store import FixtureStore, ResponseCache

KEY = "ak_test_jsearch_key"
RUN = "run-1"
DEC_12 = datetime(2026, 12, 12, 12, tzinfo=UTC).timestamp()


def job(n: int, **fields: Any) -> dict[str, Any]:
    """A JSearch job as the API returns it."""
    return {
        "job_id": f"id{n}==",
        "job_title": "Data Analyst",
        "employer_name": f"Employer {n}",
        "job_publisher": "LinkedIn",
        "job_apply_link": f"https://jobs.example.com/{n}",
        "job_description": "Analyse sales data.",
        "job_city": "Bengaluru",
        "job_state": "Karnataka",
        "job_posted_at_timestamp": int(DEC_12) - n * 3600,
        "job_employment_type": "Full-time",
        "job_min_salary": None,
        "job_max_salary": None,
        "job_salary_period": None,
        "job_highlights": {},
        **fields,
    }


def page(jobs: list[dict[str, Any]], cursor: str | None = None) -> httpx.Response:
    return httpx.Response(200, json={"status": "OK", "data": {"jobs": jobs, "cursor": cursor}})


def full_page(start: int, cursor: str | None) -> httpx.Response:
    return page([job(n) for n in range(start, start + 10)], cursor)


MakeClient = Callable[..., JSearchClient]


@pytest.fixture
def clock() -> list[float]:
    return [DEC_12]


@pytest.fixture
def make_client(tmp_path: Path, clock: list[float]) -> MakeClient:
    def make(mode: str = "live", budget: int = 150, pages: int = 5) -> JSearchClient:
        settings = JSearchSettings(
            jsearch_mode=mode,
            jsearch_api_key=KEY if mode == "live" else None,
            jsearch_call_budget=budget,
            jsearch_max_pages_per_run=pages,
        )
        cache = ResponseCache(
            tmp_path / "jsearch.sqlite", clock=lambda: clock[0], label="JSearch", window="month"
        )
        return JSearchClient(
            settings,
            cache=cache,
            fixtures=FixtureStore(tmp_path / "fixtures"),
            http=httpx.Client(),
            wait=wait_none(),
        )

    return make


@pytest.fixture
def router() -> Any:
    with respx.mock(assert_all_mocked=True, assert_all_called=False) as mock:
        yield mock


def query(
    variants: tuple[str, ...] = ("data analyst",), target: int = 100, days: int = 30
) -> SearchQuery:
    return SearchQuery(variants, "Bangalore", "in", days, target, RUN)


# ---------------------------------------------------------------------------
# JSearch: request, parsing and recording
# ---------------------------------------------------------------------------
def test_one_page_maps_every_field_and_sends_the_key_in_a_header(
    router: Any, make_client: MakeClient, tmp_path: Path
) -> None:
    raw = job(
        1,
        job_description=f"Use SQL daily. Apply with key {KEY}.",
        job_highlights={
            "Qualifications": ["3+ years of Tableau"],
            "Responsibilities": ["Own the KPI dashboards"],
            "Benefits": ["Health insurance"],
        },
        job_min_salary=80_000,
        job_max_salary=100_000,
        job_salary_period="MONTH",
        job_publisher="Naukri",
    )
    route = router.get(SEARCH_URL).mock(return_value=page([raw]))
    result = search_postings(make_client(), query())
    request = route.calls.last.request
    assert request.headers["x-api-key"] == KEY
    assert request.extensions["timeout"]["read"] == 30.0, "JSearch pages can take over 10s"
    assert dict(request.url.params) == {
        "query": "data analyst in bangalore", "country": "in", "date_posted": "month",
        "num_pages": "1",
    }  # fmt: skip
    (posting,) = result.postings
    assert posting.id == posting_id("id1==")
    assert re.fullmatch(r"jsearch-[0-9a-f]{10}", posting.id), "short and safe for a model to echo"
    assert (posting.company, posting.location, posting.publisher) == (
        "Employer 1", "Bengaluru, Karnataka", "Naukri",
    )  # fmt: skip
    assert posting.highlights == ["3+ years of Tableau", "Own the KPI dashboards"]
    assert (posting.salary_min, posting.salary_max, posting.salary_period) == (
        80_000, 100_000, "monthly",
    )  # fmt: skip
    assert posting.created == datetime.fromtimestamp(int(DEC_12) - 3600, tz=UTC)
    assert (posting.source, posting.contract_time) == ("jsearch", "full_time")
    assert posting.full_text, "JSearch returns the whole ad, so its skills can be counted alone"
    assert posting.url == "https://jobs.example.com/1"
    recorded = next((tmp_path / "fixtures").glob("*.json")).read_text()
    assert KEY not in recorded, "the key is scrubbed before anything is written"


@pytest.mark.parametrize(
    ("days", "window"), [(1, "today"), (3, "3days"), (7, "week"), (30, "month"), (90, "all")]
)
def test_date_window_is_the_tightest_that_covers_max_days_old(days: int, window: str) -> None:
    assert date_posted(days) == window


def test_postings_older_than_the_window_are_left_out_and_counted(
    router: Any, make_client: MakeClient
) -> None:
    old = job(2, job_posted_at_timestamp=int(DEC_12) - 100 * 86_400)
    router.get(SEARCH_URL).mock(return_value=page([job(1), old]))
    result = search_postings(make_client(), query(days=90))
    assert [p.id for p in result.postings] == [posting_id("id1==")]
    assert any("Left out 1 posting(s) older than the plan's window" in w for w in result.warnings)


def test_a_salary_without_a_known_period_is_dropped_and_malformed_jobs_skipped() -> None:
    odd = parse_job(job(1, job_min_salary=5, job_salary_period="FORTNIGHT"), "data analyst")
    assert (odd.salary_min, odd.salary_max) == (None, None)
    with pytest.raises(ValueError, match="no id or no title"):
        parse_job(job(2, job_title=""), "data analyst")


# ---------------------------------------------------------------------------
# JSearch: paging and the page-based budget
# ---------------------------------------------------------------------------
def test_pages_follow_the_cursor_until_the_api_says_there_is_no_next_page(
    router: Any, make_client: MakeClient
) -> None:
    route = router.get(SEARCH_URL).mock(
        side_effect=[full_page(0, "c2"), full_page(10, "c3"), page([job(20)], None)]
    )
    result = search_postings(make_client(), query())
    cursors = [call.request.url.params.get("cursor") for call in route.calls]
    assert cursors == [None, "c2", "c3"]
    assert (len(result.postings), result.live_calls) == (21, 3)
    assert result.found == {"data analyst": 21}


def test_each_page_counts_against_the_per_run_cap(router: Any, make_client: MakeClient) -> None:
    """Page 1 of both titles uses the cap of 2, so neither title gets a page 2."""
    router.get(SEARCH_URL).mock(side_effect=[full_page(n * 10, f"c{n}") for n in range(1, 9)])
    result = search_postings(make_client(pages=2), query(("data analyst", "bi analyst")))
    assert result.live_calls == 2
    assert any("JSearch per-run call cap reached (2/2)" in w for w in result.warnings)


def test_the_monthly_budget_blocks_calls_and_resets_next_month(
    router: Any, make_client: MakeClient, clock: list[float]
) -> None:
    router.get(SEARCH_URL).mock(return_value=page([job(1)]))
    client = make_client(budget=1)
    assert search_postings(client, query()).live_calls == 1
    blocked = client.fetch_page(JSearchQuery("other in bangalore", "in", "month", 30, 1), "run-2")
    assert blocked.served == "none"
    assert (
        blocked.warning == "JSearch call budget reached (1/1 this month). Using cached data only."
    )
    clock[0] = datetime(2027, 1, 1, 0, 5, tzinfo=UTC).timestamp()
    again = client.fetch_page(JSearchQuery("other in bangalore", "in", "month", 30, 1), "run-3")
    assert again.served == "live", "a new calendar month brings a new budget"


def test_replay_never_calls_and_names_the_mode_variable(
    router: Any, make_client: MakeClient
) -> None:
    result = search_postings(make_client(mode="replay"), query())
    assert result.postings == []
    assert not result.answered
    assert "Record it once with JSEARCH_MODE=live." in result.warnings[0]


@pytest.mark.parametrize(
    ("status", "message"),
    [
        (403, "JSearch rejected the API key (HTTP 403). Check JSEARCH_API_KEY in .env."),
        (429, "failed after 3 tries: JSearch returned HTTP 429."),
        (503, "failed after 3 tries: JSearch returned HTTP 503."),
    ],
)
def test_api_errors_are_warnings_never_exceptions(
    router: Any, make_client: MakeClient, status: int, message: str
) -> None:
    router.get(SEARCH_URL).mock(return_value=httpx.Response(status))
    result = search_postings(make_client(), query())
    assert result.postings == []
    assert message in result.warnings[0]


def test_an_unexpected_body_is_a_warning(router: Any, make_client: MakeClient) -> None:
    router.get(SEARCH_URL).mock(return_value=httpx.Response(200, json={"data": []}))
    result = search_postings(make_client(), query())
    assert "no 'data.jobs' list" in result.warnings[0]


def test_only_the_search_endpoint_is_ever_called() -> None:
    """The salary endpoints are salary products; the brief computes pay from postings."""
    assert SEARCH_URL == "https://api.openwebninja.com/jsearch/search-v2"
    source = Path(__file__).parents[1] / "src" / "scout" / "sources" / "jsearch.py"
    code = source.read_text().split('"""', 2)[2]  # past the module docstring
    assert "estimated-salary" not in code
    assert "company-job-salary" not in code


# ---------------------------------------------------------------------------
# Every enabled source, merged
# ---------------------------------------------------------------------------
class FakeSource:
    """A JobSource returning a scripted result."""

    def __init__(self, name: SourceName, result: SourceResult) -> None:
        self.name, self.label, self.result = name, name.capitalize(), result
        if name == "jsearch":
            self.label = "JSearch"

    def search(self, query: SearchQuery) -> SourceResult:
        return self.result

    def live_calls_left(self, run_id: str) -> int | None:
        return None


def answered(name: SourceName, *postings: Posting) -> SourceResult:
    return SourceResult(source=name, postings=list(postings), found={"data analyst": len(postings)})


def down(name: SourceName) -> SourceResult:
    label = "JSearch" if name == "jsearch" else "Adzuna"
    warning = f"{label} request for 'data analyst' failed after 3 tries: HTTP 503."
    return SourceResult(source=name, found={"data analyst": None}, warnings=[warning])


def install_sources(monkeypatch: pytest.MonkeyPatch, **results: SourceResult) -> None:
    monkeypatch.setenv("SOURCES", ",".join(results))
    get_source_settings.cache_clear()
    for name, result in results.items():
        fake = FakeSource(name, result)  # type: ignore[arg-type]
        monkeypatch.setitem(search.FACTORIES, name, lambda fake=fake: fake)


def test_results_from_every_source_are_merged_with_per_source_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adzuna_posting = Posting(id="1", title="Data Analyst")
    jsearch_posting = Posting(id="jsearch-a", title="Data Analyst", source="jsearch")
    install_sources(
        monkeypatch,
        adzuna=answered("adzuna", adzuna_posting),
        jsearch=answered("jsearch", jsearch_posting),
    )
    result = search.search_all(query())
    assert [p.id for p in result.postings] == ["1", "jsearch-a"]
    assert result.found == {"data analyst": {"Adzuna": 1, "JSearch": 1}}
    assert result.answered == ["Adzuna", "JSearch"]


def test_one_source_down_is_a_warning_and_the_other_still_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_sources(
        monkeypatch, adzuna=down("adzuna"), jsearch=answered("jsearch", Posting(id="j", title="t"))
    )
    result = search.search_all(query())
    assert [p.id for p in result.postings] == ["j"]
    assert result.answered == ["JSearch"]
    assert result.warnings == ["Adzuna request for 'data analyst' failed after 3 tries: HTTP 503."]


def test_both_sources_down_answer_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    install_sources(monkeypatch, adzuna=down("adzuna"), jsearch=down("jsearch"))
    result = search.search_all(query())
    assert (result.postings, result.answered) == ([], [])
    assert len(result.warnings) == 2


def test_a_source_that_cannot_be_configured_is_skipped_with_a_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SOURCES", "adzuna,jsearch")
    monkeypatch.setenv("JSEARCH_MODE", "live")  # and no JSEARCH_API_KEY
    monkeypatch.setitem(
        search.FACTORIES, "adzuna", lambda: FakeSource("adzuna", answered("adzuna"))
    )
    result = search.search_all(query())
    assert result.answered == ["Adzuna"]
    assert result.warnings[0].startswith("JSearch is unavailable, so it was not searched:")
    assert "JSEARCH_API_KEY is missing (required because JSEARCH_MODE=live)" in result.warnings[0]


@pytest.mark.parametrize(
    ("value", "problem"),
    [
        ("adzuna,indeed", "SOURCES: unknown source 'indeed' (use adzuna, jsearch)"),
        ("adzuna,adzuna", "SOURCES: a source is listed twice"),
    ],
)
def test_invalid_sources_are_config_errors(
    monkeypatch: pytest.MonkeyPatch, value: str, problem: str
) -> None:
    monkeypatch.setenv("SOURCES", value)
    with pytest.raises(ConfigError, match=re.escape(problem)):
        get_source_settings()


def test_jsearch_defaults_match_the_free_plan() -> None:
    settings = get_jsearch_settings()
    assert (settings.jsearch_mode, settings.jsearch_call_budget) == ("replay", 150)
    assert settings.jsearch_max_pages_per_run == 5


# ---------------------------------------------------------------------------
# Cross-source dedupe
# ---------------------------------------------------------------------------
def adzuna_ad(
    pid: str, title: str = "Data Analyst", company: str = "Acme Pvt Ltd", **kw: Any
) -> Posting:
    return Posting(id=pid, title=title, company=company, location="Bangalore, Karnataka", **kw)


def jsearch_ad(pid: str, title: str = "Data Analyst", company: str = "ACME", **kw: Any) -> Posting:
    return Posting(
        id=pid,
        title=title,
        company=company,
        location="Bengaluru, Karnataka",
        source="jsearch",
        **kw,
    )


def test_the_same_ad_on_both_sources_is_kept_once_the_richer_record_winning() -> None:
    thin = adzuna_ad("1", description="Short snippet")
    rich = jsearch_ad("jsearch-1", title="Data Analyst.", description="Full text " * 50)
    result = remove_cross_source_duplicates([thin, rich])
    assert [p.id for p in result.postings] == ["jsearch-1"]
    assert result.removed == [("1", "jsearch-1")]


def test_a_stated_salary_beats_a_longer_description() -> None:
    paid = adzuna_ad("1", salary_min=900_000, salary_max=1_100_000)
    wordy = jsearch_ad("jsearch-1", description="Full text " * 50)
    result = remove_cross_source_duplicates([wordy, paid])
    assert [p.id for p in result.postings] == ["1"]


def test_different_levels_and_same_source_twins_are_not_duplicates() -> None:
    senior = jsearch_ad("jsearch-1", title="Senior Data Analyst")
    twin = adzuna_ad("2")  # same title, company and city as "1", but the same source
    result = remove_cross_source_duplicates([adzuna_ad("1"), twin, senior])
    assert [p.id for p in result.postings] == ["1", "2", "jsearch-1"]


def test_a_new_posting_duplicating_an_earlier_fetch_is_dropped() -> None:
    result = remove_cross_source_duplicates([jsearch_ad("jsearch-1")], known=[adzuna_ad("1")])
    assert (result.postings, result.removed) == ([], [("jsearch-1", "1")])


# ---------------------------------------------------------------------------
# JSearch data downstream: highlights and period-aware pay
# ---------------------------------------------------------------------------
def test_highlights_reach_the_extraction_prompt_and_ground_skills() -> None:
    posting = jsearch_ad("jsearch-1", description="Join us.", highlights=["Advanced Tableau"])
    prompt = str(build_extraction_messages("Data Analyst", "Bangalore", [posting])[1].content)
    assert "highlights:\n- Advanced Tableau" in prompt
    item = PostingExtraction(posting_id="jsearch-1", is_relevant=True, skills=["Tableau"])
    verified = verify_extraction(BatchExtraction(items=[item]), {"jsearch-1": posting})
    assert verified.batch.items[0].skills == ["Tableau"]


def test_a_salary_quoted_from_the_highlights_is_verified() -> None:
    posting = jsearch_ad("jsearch-1", description="Join us.", highlights=["CTC: 12-18 LPA"])
    item = PostingExtraction(
        posting_id="jsearch-1", is_relevant=True, stated_salary_min=1, salary_quote="12-18 LPA"
    )
    verified = verify_extraction(BatchExtraction(items=[item]), {"jsearch-1": posting})
    kept = verified.batch.items[0]
    assert (kept.stated_salary_min, kept.stated_salary_max) == (1_200_000, 1_800_000)
    assert verified.warnings == []


def test_jsearch_salary_is_annualised_by_its_period_like_adzunas_listed_pay() -> None:
    monthly = jsearch_ad("j1", salary_min=80_000, salary_max=120_000, salary_period="monthly")
    hourly_usd = jsearch_ad(
        "j2", salary_min=50, salary_max=50, salary_period="hourly", salary_currency="USD"
    )
    postings = {p.id: p for p in (monthly, hourly_usd)}
    extractions = {pid: PostingExtraction(posting_id=pid, is_relevant=True) for pid in postings}
    pay, warnings = pay_metrics(postings, extractions, "INR")
    assert pay.evidence_ids == ["j1"]
    assert pay.median == 1_200_000, "100,000 a month x 12"
    assert pay.source_split == {"listed": 1}
    assert pay.currency_mismatch_ids == ["j2"]
    assert warnings[0].startswith("Excluded salaries not in INR")


REPO_FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def fresh_clone(monkeypatch: pytest.MonkeyPatch) -> None:
    """The working folder of a fresh clone: committed synthetic fixtures, no fixtures/live."""
    shutil.copytree(REPO_FIXTURES, Path("tests/fixtures"))
    monkeypatch.setenv("SOURCES", "adzuna,jsearch")
    get_source_settings.cache_clear()


@pytest.mark.usefixtures("fresh_clone")
def test_default_replay_serves_both_synthetic_fixtures_and_dedupes_the_planted_twins() -> None:
    """Adzuna's Cloudnest ad has no pay, so JSearch's fuller copy wins; Adzuna's Quickstep ad
    states pay, so it beats JSearch's longer copy. No other posting is merged."""
    with respx.mock(assert_all_mocked=True):  # replay: any HTTP request fails the test
        result = search.search_all(query())
    assert result.answered == ["Adzuna", "JSearch"]
    assert result.found == {"data analyst": {"Adzuna": 50, "JSearch": 10}}
    deduped = remove_cross_source_duplicates(result.postings)
    assert deduped.removed == [
        ("8000000009", posting_id("synthetic-01")),
        (posting_id("synthetic-02"), "8000000015"),
    ]
    assert len(deduped.postings) == 58
    publishers = {p.publisher for p in deduped.postings if p.source == "jsearch"}
    assert publishers == {"LinkedIn", "Naukri", "Indeed", "Glassdoor"}
    for record in (REPO_FIXTURES / "jsearch").glob("*.json"):
        assert "synthetic" in json.loads(record.read_text())


def test_budget_command_shows_jsearch_pages_this_month(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cache = ResponseCache(jsearch_module.CACHE_PATH, label="JSearch", window="month")
    record = JSearchQuery("data analyst in pune", "in", "month", 30, 1).as_record()
    cache.reserve_call(run_id=RUN, key="k", query=record, budget=150, per_run_cap=5)
    assert budget_cli.main() == 0
    out = capsys.readouterr().out
    assert "JSearch calls used this month: 1 of 150 (149 remaining)" in out
    assert "'data analyst in pune' (in) page 1" in out


# ---------------------------------------------------------------------------
# JSearch: search scope and the remote filter
# ---------------------------------------------------------------------------
def test_a_remote_country_wide_search_asks_jsearch_for_work_from_home(
    router: Any, make_client: MakeClient
) -> None:
    route = router.get(SEARCH_URL).mock(return_value=page([job(1)]))
    remote = SearchQuery(("ai engineer intern",), "India", "in", 30, 10, RUN, "country", True)
    search_postings(make_client(), remote)
    assert dict(route.calls.last.request.url.params) == {
        "query": "ai engineer intern in india", "country": "in", "date_posted": "month",
        "num_pages": "1", "work_from_home": "true",
    }  # fmt: skip


def test_the_remote_filter_is_part_of_the_key_only_when_set() -> None:
    """On-site recordings keep their keys; a remote page is never served for an on-site one."""
    onsite = JSearchQuery("data analyst in pune", "in", "month", 30, 1)
    remote = JSearchQuery("data analyst in pune", "in", "month", 30, 1, remote=True)
    assert "work_from_home" not in onsite.as_record()
    assert onsite.key != remote.key
    assert remote.describe() == "'data analyst in pune' (in, month, remote) page 1"


def test_short_page_with_cursor_still_has_more(router: Any, make_client: MakeClient) -> None:
    route = router.get(SEARCH_URL).mock(side_effect=[page([job(0)], "next"), page([job(1)], None)])
    result = search_postings(make_client(), query())
    assert len(result.postings) == 2
    assert route.calls[1].request.url.params["cursor"] == "next"
