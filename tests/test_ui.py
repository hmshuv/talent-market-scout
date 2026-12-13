"""The web UI's logic without Streamlit: tiles, chart rows, plan edits, saved runs, the live
switch, the run driver and the budget records. The app itself is tested in
test_streamlit_app.py; here every figure is checked against the synthetic fixture.

The tile tests pair fixed_brief() (test_render: run notes, salary band) with the fixture's
metrics (50 postings), so the volume caption's '5 postings' is fixed_brief's split.
"""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from scout.graph import build_graph, memory_checkpointer
from scout.nodes.render import evidence
from scout.schemas import Comparison, Counted, FetchedAd, MarketMetrics, Posting, SearchPlan
from scout.sources.budget import describe_query, source_budgets
from scout.ui import modes, runner, view
from scout.ui.saved import SavedRunError, from_state, list_runs, load_run
from tests.brief_fixture import fixture_state
from tests.fakes import InstallModels, InstallSearch
from tests.test_graph import CLEAR, EXTRACTION, PLAN, VAGUE, search
from tests.test_render import fixed_brief, postings


@pytest.fixture
def metrics() -> MarketMetrics:
    return fixture_state()["metrics"]


# ---------------------------------------------------------------------------
# Tiles and chart rows
# ---------------------------------------------------------------------------
def test_tiles_show_volume_freshness_pay_and_top_skill(metrics: MarketMetrics) -> None:
    volume, fresh, pay, skill = view.tiles(metrics, fixed_brief().run_notes)
    assert (volume.value, fresh.value, skill.value) == ("50", "66%", "SQL")
    assert volume.label == "Job ads read"
    assert volume.caption == "Adzuna lists 211 live ads for this search"
    assert fresh.caption == "33 of 50 ads with a date"
    assert pay.value == "₹14.5 LPA"
    assert pay.caption == (
        "typical range ₹11 LPA to ₹15.5 LPA; 7 stated salaries; treat it as a rough guide"
    )
    assert skill.caption == "in 4 of 11 ads that list skills"
    assert (volume.confidence, pay.confidence) == (None, "Low"), "badge only below High"
    assert len(pay.evidence_ids) == 7
    assert len(fresh.evidence_ids) == 33


def test_tiles_need_no_brief_so_streamed_metrics_show_them(metrics: MarketMetrics) -> None:
    volume = view.tiles(metrics)[0]
    assert (volume.value, volume.caption) == ("50", "Adzuna lists 211 live ads for this search")


def test_an_adzuna_total_below_the_sample_is_not_shown_as_the_market(
    metrics: MarketMetrics,
) -> None:
    """Below the sample, Adzuna's total measures its keyword match, not the market."""
    small = metrics.model_copy(deep=True)
    small.demand.market_size = 12
    assert view.tiles(small)[0].caption == "from the job sites we searched"


def test_tiles_say_not_enough_data_instead_of_a_number(metrics: MarketMetrics) -> None:
    thin = metrics.model_copy(deep=True)
    thin.coverage["pay"].eligible = False
    thin.coverage["skills"].eligible = False
    thin.demand.dated_count = 0
    _, fresh, pay, skill = view.tiles(thin)
    assert (fresh.value, fresh.caption) == ("n/a", "no posting dates")
    assert (pay.value, pay.caption) == ("Not enough data", "7 of 50 ads state pay")
    assert (skill.value, skill.caption) == ("Not enough data", "too few ads list skills")
    assert view.skill_rows(thin) == []


def test_full_text_basis_is_named_on_the_skill_tile(metrics: MarketMetrics) -> None:
    full = metrics.model_copy(deep=True)
    full.skills.basis = "full_text"
    assert view.tiles(full)[3].caption == "in 4 of 11 ads that list skills (full ads only)"


def test_chart_rows_hold_the_metric_figures(metrics: MarketMetrics) -> None:
    assert [(r["skill"], r["postings"]) for r in view.skill_rows(metrics)] == [
        ("SQL", 4), ("Power BI", 3), ("Python", 2),
    ]  # fmt: skip
    assert view.freshness_rows(metrics)[1] == {
        "window": "last 14 days", "postings": 33, "share": 0.66,
    }  # fmt: skip
    employers = view.employer_rows(metrics)
    assert len(employers) == 5
    assert all(row["postings"] >= 2 for row in employers)
    assert [row["pay"] for row in view.pay_rows(metrics)][1:4] == [
        1_100_000, 1_450_000, 1_550_000,
    ]  # fmt: skip
    stipend = metrics.model_copy(deep=True)
    stipend.pay.period = "monthly"
    assert [row["pay"] for row in view.pay_rows(stipend)][2] == 120_833  # ₹14.5 LPA / 12


def test_a_stipend_tile_names_the_period_once(metrics: MarketMetrics) -> None:
    stipend = metrics.model_copy(deep=True)
    stipend.pay.period = "monthly"
    tile = next(t for t in view.tiles(stipend) if t.label.startswith("Median"))
    assert tile.label == "Median monthly stipend"
    assert "/month" not in tile.value + tile.caption
    assert tile.value == "₹1,20,833"


def test_one_posting_per_employer_reads_as_fragmented_hiring(metrics: MarketMetrics) -> None:
    assert view.employer_chart(metrics).note is None
    spread = metrics.model_copy(deep=True)
    for item in spread.demand.top_employers:
        item.count = 1
    spread.demand.unique_employers = 41
    chart = view.employer_chart(spread)
    assert chart.bars == ()
    assert chart.note == "41 employers, none with more than one posting (fragmented hiring)."
    spread.demand.unique_employers = 0
    assert view.employer_chart(spread).note == "No named employers."


def test_no_pay_chart_without_an_eligible_band(metrics: MarketMetrics) -> None:
    thin = metrics.model_copy(deep=True)
    thin.coverage["pay"].eligible = False
    assert view.pay_rows(thin) == []
    thin.pay.median = None
    assert view.pay_rows(thin) == []


# ---------------------------------------------------------------------------
# Stepper, plan edits, evidence links, the graph diagram
# ---------------------------------------------------------------------------
def test_stepper_follows_pauses_nodes_and_the_brief() -> None:
    clarify = runner.Pause(id="i", kind="clarify", payload={})
    assert view.current_step({}, clarify, "intake") == 1
    assert view.current_step({}, None, "fetch") == 3
    assert view.current_step({"brief": object()}, None, "intake") == len(view.STEPS) - 1
    assert view.current_step({}, None, None) == 0


def test_a_stopped_run_shows_the_steps_it_ran_done_and_the_rest_skipped() -> None:
    stopped = {"stop_notice": object()}
    asked = ["intake", "clarify", "intake", "stop"]
    assert view.step_states(stopped, None, asked) == [
        "done", "done", "skipped", "skipped", "skipped", "skipped",
    ]  # fmt: skip
    searched = ["intake", "plan", "approve_plan", "fetch", "stop"]
    assert view.step_states(stopped, None, searched) == [
        "done", "skipped", "done", "done", "skipped", "skipped",
    ]  # fmt: skip


def test_a_running_step_is_current_a_bypassed_one_skipped_and_later_ones_to_do() -> None:
    nodes = ["intake", "plan", "approve_plan", "fetch"]
    assert view.step_states({}, None, nodes) == [
        "done", "skipped", "done", "current", "todo", "todo",
    ]  # fmt: skip
    done = [*nodes, "analyse_batch", "merge", "compute_metrics", "write_brief", "render"]
    assert view.step_states({"brief": object()}, None, done) == [
        "done", "skipped", "done", "done", "done", "done",
    ]  # fmt: skip


def test_a_pause_is_the_current_step() -> None:
    clarify = runner.Pause("id", "clarify", {})
    assert view.step_states({}, clarify, ["intake"]) == [
        "done", "current", "todo", "todo", "todo", "todo",
    ]  # fmt: skip


def test_plan_changes_keep_only_edited_fields() -> None:
    plan = SearchPlan.model_validate(PLAN | {"location": "Bangalore"})
    unchanged = {
        "title_variants": " data analyst ,business intelligence analyst, ",
        "location": "Bangalore", "country_code": "in", "max_days_old": 30,
        "target_postings": 100,
    }  # fmt: skip
    assert view.plan_changes(plan, unchanged) == {}
    edited = unchanged | {"title_variants": "data analyst", "max_days_old": 60}
    assert view.plan_changes(plan, edited) == {
        "title_variants": ["data analyst"], "max_days_old": 60,
    }  # fmt: skip


def test_evidence_links_skip_unknown_ids_and_escape_brackets() -> None:
    cited = evidence(fixed_brief(), postings())
    links = view.evidence_links(["p0", "missing", "p2"], cited)
    assert links == [
        "[Senior Data Analyst (SQL), Lumenics](https://www.adzuna.in/details/0)",
        "[Data Analyst](https://www.adzuna.in/details/2)",
    ]


def test_graph_dot_draws_every_node_and_dashes_routing_edges(valid_env: dict[str, str]) -> None:
    dot = view.graph_dot(build_graph(checkpointer=memory_checkpointer()))
    for node in ("intake", "clarify", "approve_plan", "analyse_batch", "render"):
        assert f'"{node}" [id="{node}"];' in dot
    assert '"fetch" -> "broaden" [style=dashed];' in dot
    assert '"merge" -> "compute_metrics" [style=dashed];' in dot
    assert '"merge" -> "analysis_failed" [style=dashed];' in dot


# ---------------------------------------------------------------------------
# The run driver (shared with the CLI)
# ---------------------------------------------------------------------------
def test_runner_pauses_resumes_by_id_and_forwards_progress(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    install_models([VAGUE, CLEAR, PLAN, search(), *EXTRACTION])
    fake_search(50)
    graph, config = build_graph(checkpointer=memory_checkpointer()), runner.new_run_config()
    seen: list[str] = []
    first = runner.step(
        graph, runner.start("data analyst"), config, lambda e: seen.append(e["node"])
    )
    assert first.pause is not None
    assert first.pause.kind == "clarify"
    assert seen[0] == "intake"
    assert [e["node"] for e in first.events] == seen
    second = runner.step(graph, runner.answer(first.pause, ["Bangalore"]), config, print)
    assert second.pause is not None
    assert second.pause.kind == "approve_plan"
    done = runner.step(graph, runner.answer(second.pause, "approve"), config, print)
    assert done.pause is None
    assert done.values["brief"].role == "Data Analyst"
    assert (
        runner.new_run_config()["configurable"]["thread_id"] != config["configurable"]["thread_id"]
    )


# ---------------------------------------------------------------------------
# Saved runs
# ---------------------------------------------------------------------------
def finished_run(install_models: InstallModels, fake_search: InstallSearch) -> dict[str, Any]:
    install_models([CLEAR, PLAN, search(), *EXTRACTION])
    fake_search(50)
    graph, config = build_graph(checkpointer=memory_checkpointer()), runner.new_run_config()
    paused = runner.step(graph, runner.start("data analyst bangalore"), config, print).pause
    assert paused is not None
    return runner.step(graph, runner.answer(paused, "approve"), config, print).values


def test_a_finished_run_loads_from_its_folder_with_every_download(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    values = finished_run(install_models, fake_search)
    record = from_state(values)
    assert record.brief == values["brief"]
    assert record.metrics == values["metrics"]
    assert sorted(record.files) == [
        "brief.json", "brief.md", "evidence.json", "metrics.json", "trace.json", "transcript.json",
    ]  # fmt: skip
    cited = {pid for insight in record.brief.insights for pid in insight.evidence_ids}
    assert set(record.evidence) == cited
    assert record.uses_adzuna
    assert list_runs() == [Path(values["output_dir"])]


def test_a_run_whose_folder_is_gone_is_shown_from_state(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    values = finished_run(install_models, fake_search)
    for file in Path(values["output_dir"]).iterdir():
        file.unlink()
    record = from_state(values)
    assert record.markdown == values["brief_markdown"]
    assert sorted(record.files) == ["brief.json", "brief.md", "transcript.json"]


def test_a_broken_folder_is_a_saved_run_error(tmp_path: Path) -> None:
    (tmp_path / "bad").mkdir()
    (tmp_path / "bad" / "brief.json").write_text("{not json")
    with pytest.raises(SavedRunError, match=r"does not hold a readable brief\.json"):
        load_run(tmp_path / "bad")
    with pytest.raises(SavedRunError):
        load_run(tmp_path / "missing")


def test_runs_are_listed_samples_first_then_newest(tmp_path: Path) -> None:
    for folder in ("samples/a", "runs/20261201-x", "runs/20261202-y", "runs/empty"):
        (tmp_path / folder).mkdir(parents=True)
        if "empty" not in folder:
            (tmp_path / folder / "brief.json").write_text("{}")
    assert [p.name for p in list_runs((tmp_path / "samples", tmp_path / "runs"))] == [
        "a", "20261202-y", "20261201-x",
    ]  # fmt: skip


def test_jsearch_links_keep_their_query_string() -> None:
    brief = fixed_brief()
    board = {
        "p0": Posting(id="p0", title="Analyst", source="jsearch",
                      url="https://in.indeed.com/viewjob?jk=abc123"),
        "p1": Posting(id="p1", title="Analyst", url="https://www.adzuna.in/details/1?se=x&v=y"),
    }  # fmt: skip
    cited = evidence(brief, board)
    assert cited["p0"]["url"] == "https://in.indeed.com/viewjob?jk=abc123"
    assert cited["p1"]["url"] == "https://www.adzuna.in/details/1"
    assert cited["p0"]["source"] == "jsearch"


# ---------------------------------------------------------------------------
# The live-mode switch
# ---------------------------------------------------------------------------
def test_live_mode_is_refused_unless_allowed(valid_env: dict[str, str]) -> None:
    assert not modes.live_mode_allowed()
    assert modes.set_mode("live") == [modes.LIVE_MODE_OFF]
    assert modes.current_mode() == "replay"
    assert "ADZUNA_MODE" not in os.environ


def test_live_mode_switches_every_source_when_allowed(valid_env: dict[str, str]) -> None:
    os.environ["ALLOW_LIVE_MODE"] = "true"
    assert modes.live_mode_allowed()
    os.environ["SOURCES"] = "adzuna,jsearch"
    os.environ["JSEARCH_API_KEY"] = "test-jsearch-key"
    assert modes.set_mode("live") == []
    assert (os.environ["ADZUNA_MODE"], os.environ["JSEARCH_MODE"]) == ("live", "live")
    assert modes.current_mode() == "live"
    assert modes.set_mode("replay") == []
    assert modes.current_mode() == "replay"


def test_a_live_source_without_its_key_restores_the_previous_mode(
    valid_env: dict[str, str],
) -> None:
    os.environ |= {"ALLOW_LIVE_MODE": "true", "SOURCES": "adzuna,jsearch"}
    problems = modes.set_mode("live")
    assert any("JSEARCH_API_KEY" in problem for problem in problems)
    assert "ADZUNA_MODE" not in os.environ
    assert modes.current_mode() == "replay"


def test_a_disabled_source_is_left_alone(valid_env: dict[str, str]) -> None:
    """SOURCES=adzuna: JSearch has no key, so switching it to live would break its settings."""
    os.environ["ALLOW_LIVE_MODE"] = "true"
    assert modes.set_mode("live") == []
    assert os.environ["ADZUNA_MODE"] == "live"
    assert "JSEARCH_MODE" not in os.environ
    assert modes.current_mode() == "live"


def test_an_unreadable_switch_is_off(valid_env: dict[str, str]) -> None:
    os.environ["ALLOW_LIVE_MODE"] = "perhaps"
    assert not modes.live_mode_allowed()


# ---------------------------------------------------------------------------
# Budgets
# ---------------------------------------------------------------------------
def test_budgets_start_full_for_both_sources(valid_env: dict[str, str]) -> None:
    adzuna, jsearch = source_budgets()
    assert (adzuna.label, adzuna.used, adzuna.remaining, adzuna.period) == ("Adzuna", 0, 25, "")
    assert (jsearch.label, jsearch.remaining, jsearch.period) == ("JSearch", 150, " this month")
    assert adzuna.last_call is None
    assert adzuna.recorded == 0


def test_describe_query_reads_either_source() -> None:
    adzuna = {"what": "data analyst", "where": "Pune", "country": "in", "page": 1}
    assert describe_query(adzuna) == "'data analyst' in Pune (in) page 1"
    jsearch = {"query": "data analyst in pune", "country": "in", "page": 2}
    assert describe_query(jsearch) == "'data analyst in pune' (in) page 2"


# ---------------------------------------------------------------------------
# Pay strip, skills chart and dated changes (shared by Streamlit and the web API)
# ---------------------------------------------------------------------------
def test_the_pay_strip_spans_min_to_max_with_the_middle_50_shaded(metrics: MarketMetrics) -> None:
    strip = view.pay_strip(metrics)
    assert strip is not None
    low, p25, median, p75, high = strip.marks
    assert (low.at, high.at) == (0.0, 100.0)
    assert strip.band == (p25.at, p75.at)
    assert low.at < p25.at <= median.at <= p75.at < high.at
    assert low.evidence_ids == tuple(metrics.pay.minimum_ids)
    assert high.evidence_ids == tuple(metrics.pay.maximum_ids)
    for mark in strip.marks:
        assert mark.value in strip.description, "the text alternative states every figure"
    assert "7 stated salaries" in strip.description


def test_no_pay_strip_below_the_floor_or_without_a_range(metrics: MarketMetrics) -> None:
    thin = metrics.model_copy(deep=True)
    thin.coverage["pay"].eligible = False
    assert view.pay_strip(thin) is None
    old = metrics.model_copy(deep=True)
    old.pay.minimum = None  # metrics saved before the range was recorded
    assert view.pay_strip(old) is None


def test_a_single_salary_value_sits_mid_strip(metrics: MarketMetrics) -> None:
    flat = metrics.model_copy(deep=True)
    pay = flat.pay
    pay.minimum = pay.p25 = pay.median = pay.p75 = pay.maximum = 1_000_000
    strip = view.pay_strip(flat)
    assert strip is not None
    assert {mark.at for mark in strip.marks} == {50.0}


def test_the_skills_chart_draws_ten_and_folds_the_rest(metrics: MarketMetrics) -> None:
    many = metrics.model_copy(deep=True)
    ids = [f"p{i}" for i in range(20)]
    many.skills.top_skills = [
        Counted(label=f"Skill {i}", count=14 - i, share=(14 - i) / 20, evidence_ids=ids[: 14 - i])
        for i in range(14)
    ]
    chart = view.skill_chart(many)
    assert chart is not None
    assert [bar.count for bar in chart.bars] == list(range(14, 4, -1))
    assert [bar.label for bar in chart.more] == [f"Skill {i}" for i in range(10, 14)]
    assert chart.base == "of 11 ads that list skills"


def test_a_single_mention_is_folded_not_drawn(metrics: MarketMetrics) -> None:
    chart = view.skill_chart(metrics)
    assert chart is not None
    assert all(bar.count >= 2 for bar in chart.bars)
    assert {bar.count for bar in chart.more} == {1}


def test_changes_are_the_briefs_dated_trend_facts(metrics: MarketMetrics) -> None:
    assert view.changes(metrics) == [], "a first run has nothing to compare"
    later = metrics.model_copy(
        update={
            "previous": Comparison(
                date=datetime(2026, 12, 1, tzinfo=UTC),
                run="r1",
                count=40,
                employers=30,
                disclosure=0.1,
            )
        }
    )
    texts = [change.text for change in view.changes(later)]
    assert texts[0].startswith("Sample comparison since 2026-12-01: analysed postings 40 to 50")
    assert texts[1].startswith("Pay disclosure since 2026-12-01: 10% of 40 postings")


@pytest.mark.parametrize(
    ("count", "noun", "shown"),
    [(1, "stated salary", "1 stated salary"), (7, "stated salary", "7 stated salaries"),
     (2, "day", "2 days"), (0, "posting", "0 postings")],
)  # fmt: skip
def test_counts_read_naturally(count: int, noun: str, shown: str) -> None:
    assert view.plural(count, noun) == shown


def test_an_ad_links_its_title_and_escapes_brackets() -> None:
    ad = FetchedAd(id="a", title="Analyst [Remote]", company="Acme", url="https://e.com/a")
    assert view.ad_markdown(ad) == "[Analyst \\[Remote\\]](https://e.com/a) · Acme"
    assert view.ad_markdown(FetchedAd(id="b", title="Analyst", location="Pune")) == (
        "Analyst · Pune"
    )
