"""The Streamlit app, driven headless with AppTest: the real script and compiled graph, with
scripted models and search (the same fixtures as the graph tests), so it runs offline.

Covers: first render (live switch off by default), a clear request through the plan card
to the brief, a clarify round, the stop notice, opening a saved run, and a configuration
problem shown as a message, not a traceback.
"""

from __future__ import annotations

import ast
import json
import os
from collections.abc import Iterator
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from scout import config
from scout.sources.public import admit_live_run
from scout.ui.modes import LIVE_MODE_OFF
from tests.fakes import InstallModels, InstallSearch
from tests.test_graph import CLEAR, EXTRACTION, PLAN, VAGUE, search
from tests.test_ui import finished_run

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
TIMEOUT = 60
"""Seconds per script run: the first run imports altair and builds the graph."""


@pytest.fixture(autouse=True)
def fresh_graph() -> Iterator[None]:
    """The app caches its graph per process; each test gets one built under its own patches."""
    st.cache_resource.clear()
    yield
    st.cache_resource.clear()


def open_app() -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=TIMEOUT).run()
    assert not at.exception, at.exception
    return at


def submit(at: AppTest, label: str) -> AppTest:
    """Press the form button with this label and rerun."""
    next(b for b in at.button if b.label == label).click().run()
    assert not at.exception, at.exception
    return at


def page_text(at: AppTest) -> str:
    parts = [*at.markdown, *at.caption, *at.header, *at.subheader, *at.warning, *at.error]
    return "\n".join(str(part.value) for part in parts)


def test_no_bare_strings_at_module_level() -> None:
    """Streamlit's magic writes a bare module-level string on the page (the docstring aside),
    as happened with a docstring under a constant; .streamlit/config.toml turns magic off,
    but only when the app is started from the repo root."""
    body = ast.parse(APP.read_text(encoding="utf-8")).body[1:]
    floating = [
        node.lineno
        for node in body
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
    ]
    assert floating == []


def test_first_render_offers_a_request_and_keeps_live_mode_off(valid_env: dict[str, str]) -> None:
    at = open_app()
    assert at.header[0].value == "Who are you hiring, and where?"
    switch = at.sidebar.segmented_control[0]
    assert switch.disabled
    assert switch.value == "Replay"
    assert LIVE_MODE_OFF in page_text(at)
    assert at.sidebar.progress[0].proto.text == "Adzuna: 25 of 25 calls left"


def test_live_switch_is_enabled_when_allowed(valid_env: dict[str, str]) -> None:
    os.environ["ALLOW_LIVE_MODE"] = "true"
    at = open_app()
    assert not at.sidebar.segmented_control[0].disabled
    at.sidebar.segmented_control[0].set_value("Live").run()
    assert not at.exception
    assert os.environ["ADZUNA_MODE"] == "live"
    assert "Live: every new search spends API calls" in page_text(at)


def test_example_request_runs_through_the_plan_card_to_the_brief(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    install_models([CLEAR, PLAN, search(), *EXTRACTION])
    searcher = fake_search(50)
    at = open_app()
    at.text_input[0].input("Data Analyst, Bangalore")
    submit(at, "Research")
    assert not at.exception, at.exception
    assert at.subheader[0].value == "Proposed search"
    assert at.text_input[1].value == "Bangalore", "the city the user asked for, not the model's"
    assert searcher.searches == [], "nothing is fetched before approval"

    submit(at, "Approve and search")
    assert len(searcher.searches) == 1
    assert at.header[0].value == "Data Analyst, Bangalore"
    assert [m.label for m in at.metric] == [
        "Job ads read", "Posted in the last 14 days", "Median annual pay", "Top skill",
    ]  # fmt: skip
    assert at.metric[0].value == "50"
    assert "Jobs by Adzuna" in page_text(at)
    assert {b.label for b in at.get("download_button")} >= {"brief.md", "brief.json"}


def test_plan_edits_are_sent_as_changed_fields_only(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    install_models([CLEAR, PLAN, search(60), *EXTRACTION])
    searcher = fake_search(50)
    at = open_app()
    at.text_input[0].input("data analyst bangalore")
    submit(at, "Research")
    at.number_input[0].set_value(60)
    submit(at, "Approve and search")
    assert searcher.searches[0].max_days_old == 60
    assert "max_days_old: 30 -> 60" in page_text(at)


def test_clarify_card_asks_then_resumes_with_the_answer(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    install_models([VAGUE, CLEAR, PLAN, search(), *EXTRACTION])
    fake_search(50)
    at = open_app()
    at.text_input[0].input("data analyst")
    submit(at, "Research")
    assert at.subheader[0].value == "A few questions first"
    assert at.text_input[0].label == "Where should we search? India · US · UK"
    at.text_input[0].input("Bangalore")
    submit(at, "Answer")
    assert at.subheader[0].value == "Proposed search"


def test_two_vague_answers_end_in_the_stop_notice(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    install_models([VAGUE, VAGUE, VAGUE])
    searcher = fake_search()
    at = open_app()
    at.text_input[0].input("data analyst")
    submit(at, "Research")
    for _ in range(2):
        at.text_input[0].input("no idea")
        submit(at, "Answer")
    text = page_text(at)
    assert "What is still missing" in text
    assert "No similar saved searches." in text
    assert "Questions and your answers" in text
    assert "- Where should we search? India · US · UK → *no idea*" in text
    assert "Plan (skipped)" in text, "steps never reached are skipped, not pending"
    assert "Data Analyst, Bangalore" not in [b.label for b in at.button]
    assert searcher.searches == []


def test_a_saved_run_opens_from_the_sidebar(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    values = finished_run(install_models, fake_search)
    sample = Path("samples") / "demo"
    sample.parent.mkdir()
    Path(values["output_dir"]).rename(sample)
    at = open_app()
    assert at.sidebar.selectbox[0].value == sample
    next(b for b in at.sidebar.button if b.label == "Open").click().run()
    assert not at.exception, at.exception
    assert at.header[0].value == "Data Analyst, Bangalore"
    assert len(at.metric) == 4
    assert "Jobs by Adzuna" in page_text(at)


def test_a_configuration_problem_is_a_message_not_a_traceback() -> None:
    at = open_app()
    assert at.error[0].value.startswith("Configuration problem")
    assert "FAST_MODELS is missing" in page_text(at)
    assert not at.sidebar.button, "nothing else is drawn until the configuration is fixed"


# ---------------------------------------------------------------------------
# The replay library, the plan-card recording check and the visitor caps
# ---------------------------------------------------------------------------
def record(query: str, country: str = "in") -> None:
    """A JSearch recording in the test's working folder, as a live run would save it."""
    folder = Path("fixtures/live/jsearch")
    folder.mkdir(parents=True, exist_ok=True)
    record = {
        "query": {"country": country, "date_posted": "month", "page": 1, "query": query},
        "recorded_at": "2026-12-13T00:00:00+00:00",
        "response": {"status": "OK", "data": {"jobs": []}},
    }
    (folder / f"{abs(hash(query))}.json").write_text(json.dumps(record))


def test_the_gallery_lists_every_recorded_search_and_replays_one_as_recorded(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    os.environ["SOURCES"] = "adzuna,jsearch"
    record("software engineer in bangalore")
    record("data analyst in london", "gb")
    install_models([CLEAR, PLAN, search(), *EXTRACTION])
    searcher = fake_search(50)
    at = open_app()
    assert at.sidebar.button(key="recorded-Data Analyst, London").label == "Data Analyst, London"
    at.sidebar.button(key="recorded-Software Engineer, Bangalore").click().run()
    assert not at.exception, at.exception
    first = searcher.searches[0]  # the plan pause was answered with the recording's edits
    assert (first.title_variants, first.location, first.country, first.max_days_old) == (
        ["software engineer"], "bangalore", "in", 30,
    )  # fmt: skip


def test_a_plan_with_no_recording_warns_and_offers_the_recorded_searches(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    os.environ["SOURCES"] = "adzuna,jsearch"
    record("software engineer in bangalore")
    install_models([CLEAR, PLAN])
    searcher = fake_search(50)
    at = open_app()
    at.text_input[0].input("Data Analyst, Bangalore")
    submit(at, "Research")
    assert "None of these searches has been recorded" in at.warning[0].value
    assert at.button(key="use-Software Engineer, Bangalore").label == "Software Engineer, Bangalore"
    at.button(key="cancel-plan").click().run()
    assert at.header[0].value == "Who are you hiring, and where?"
    assert searcher.searches == [], "cancelled before any search"


def test_a_visitor_over_the_hourly_cap_is_offered_recorded_searches(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    install_models([])
    os.environ.update({"SOURCES": "jsearch", "JSEARCH_MODE": "live", "JSEARCH_API_KEY": "k"})
    for cached in (config.get_source_settings, config.get_jsearch_settings):
        cached.cache_clear()  # read before the switch to live
    record("software engineer in bangalore")
    searcher = fake_search(50)
    assert admit_live_run("an-earlier-run", "unknown") is None  # this visitor's hour is used
    at = open_app()
    at.text_input[0].input("Data Analyst, Bangalore")
    submit(at, "Research")
    assert "1 live search per visitor per hour" in at.info[0].value
    assert at.button(key="cap-Software Engineer, Bangalore").label == "Software Engineer, Bangalore"
    assert searcher.searches == []


def test_browser_restores_only_its_own_paused_thread(install_models):
    install_models([CLEAR, PLAN])
    app = open_app()
    app.text_input[0].input("Data Analyst, Bangalore")
    submit(app, "Research")
    key = app.session_state["profile_token"]
    thread = app.session_state["run_config"]["configurable"]["thread_id"]
    st.cache_resource.clear()
    fresh = open_app()

    def enter(label, value):
        next(w for w in fresh.sidebar.text_input if w.label == label).input(value)

    def click(label):
        next(b for b in fresh.sidebar.button if b.label == label).click().run()
        assert not fresh.exception

    enter("Resume thread ID", thread)
    click("Resume paused run")
    assert "No paused run" in fresh.sidebar.error[0].value
    enter("Restore profile key", key)
    click("Restore profile")
    enter("Resume thread ID", thread)
    click("Resume paused run")
    assert fresh.subheader[0].value == "Proposed search"
    assert fresh.session_state["run_config"]["configurable"]["thread_id"] == thread


def test_another_browser_does_not_list_my_transcript(install_models, fake_search):
    install_models([CLEAR, PLAN, search(), *EXTRACTION])
    fake_search(30)
    app = open_app()
    app.text_input[0].input("Data Analyst, Bangalore")
    submit(app, "Research")
    submit(app, "Approve and search")
    assert app.sidebar.selectbox
    assert not open_app().sidebar.selectbox


def test_a_failed_analysis_shows_the_ads_and_retry_writes_the_brief(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    busy = Exception("Error code: 429 - rate limit reached")
    install_models([CLEAR, PLAN, search(), busy, *EXTRACTION], [busy])
    searcher = fake_search(50)
    at = open_app()
    at.text_input[0].input("Data Analyst, Bangalore")
    submit(at, "Research")
    submit(at, "Approve and search")
    assert at.warning[0].value == (
        "Found 50 ads but couldn't analyse them right now (the AI models are at capacity)."
    )
    assert "**Ads found (50)**" in page_text(at)
    submit(at, "Retry analysis")
    assert len(searcher.searches) == 1, "the retry made no new search"
    assert at.metric[0].value == "50"
