"""Run the real graph behind HTTP, with fake models and offline sources."""

import json
import os
import shutil
from pathlib import Path

import pytest
from api.journal import Journal
from api.main import create_app
from api.service import live_available, run_mode
from fastapi import HTTPException
from fastapi.testclient import TestClient

from scout import config
from scout.sources.jsearch import get_jsearch_source
from tests.test_graph import CLEAR, EXTRACTION, PLAN, VAGUE, search


@pytest.fixture
def client():
    with TestClient(create_app()) as c:
        yield c


def test_portable_sample_without_credentials(client):
    shutil.copytree(Path(__file__).parent / "fixtures", "tests/fixtures")
    manifest = client.get("/samples").json()
    assert not manifest["configured"]
    sample = client.get("/samples/" + manifest["samples"][0]["id"]).json()
    assert sample["brief"]["role"] == "Data Analyst"
    assert sample["brief"]["location"] == "Bangalore"
    assert sample["metrics"]["demand"]["market_size"] == 211
    assert any(e["event"] == "model" for e in sample["trace"])
    assert sample["trace"][-1]["node"] == "render"
    assert (
        sample["metrics"]["demand"]["relevant_count"]
        == sample["brief"]["run_notes"]["postings_analysed"]
    )
    assert sample["brief"]["run_notes"]["technical"]["models_used"]
    assert sample["evidence"]
    assert "Jobs by Adzuna" in sample["markdown"]
    assert client.post("/runs", json={"request": "Data Analyst"}).status_code == 503


def test_session_and_flow(client, install_models, fake_search):
    install_models([VAGUE, CLEAR, PLAN, search(), *EXTRACTION])
    fake_search(35)
    key = client.post("/runs", json={"request": "Data Analyst"}).json()["id"]
    url = "/runs/" + key
    with TestClient(client.app) as other:
        assert other.get(url).status_code == 404
    offset = 0
    for kind, value in [
        ("clarify", ["Bangalore"]),
        ("approve_plan", "approve"),
        ("complete", None),
    ]:
        response = client.get(url + "/events", params={"after": offset})
        assert response.headers["content-type"].startswith("text/event-stream")
        chunks = response.text.strip().split("\n\n")
        offset = int(chunks[-1].splitlines()[0].split(":")[1])
        last = json.loads(chunks[-1].split("data: ")[1])
        if value is None:
            assert last["type"] == "complete"
            assert '"type": "metrics"' in response.text
            break
        assert last["kind"] == kind
        body = {"pause_id": last["id"], "value": value}
        assert client.post(url + "/resume", json=body).status_code == 202
        assert client.post(url + "/resume", json=body).status_code == 409
    report = client.get(url).json()
    assert report["metrics"]["demand"]["relevant_count"] == 35
    assert report["trace"][-1]["event"] == "finish"
    assert report["brief"]["role"] == "Data Analyst"
    assert client.delete("/prefs").json() == {"prefs": {}, "clarifications": {}}


def test_the_page_cannot_choose_the_mode(client):
    """The server picks saved or live data; a request naming a mode is refused outright."""
    assert client.post("/runs", json={"mode": "live", "request": "test"}).status_code == 422
    assert client.post("/runs", json={"owner_mode": True, "request": "test"}).status_code == 422
    assert client.post("/owner", json={"passcode": "x" * 24}).status_code in (404, 405)


def reread_settings() -> None:
    """Settings are read once per process; a changed environment needs a restart, or this."""
    for cached in (config.get_ui_settings, config.get_source_settings,
                   config.get_jsearch_settings, get_jsearch_source):  # fmt: skip
        cached.cache_clear()


def go_live() -> None:
    os.environ |= {
        "ALLOW_LIVE_MODE": "true",
        "SOURCES": "adzuna,jsearch",
        "JSEARCH_API_KEY": "test-jsearch-key",
    }
    reread_settings()


def test_live_only_when_the_operator_allows_it(valid_env):
    assert (live_available(), run_mode()) == (False, "replay"), "ALLOW_LIVE_MODE is off"
    go_live()
    assert (live_available(), run_mode()) == (True, "live")


def test_live_needs_jsearch_enabled_with_its_key(valid_env):
    os.environ["ALLOW_LIVE_MODE"] = "true"
    assert run_mode() == "replay", "SOURCES=adzuna only"


def test_a_spent_budget_means_saved_data_not_a_refusal(valid_env):
    go_live()
    os.environ |= {"JSEARCH_CALL_BUDGET": "60", "JSEARCH_RESERVED_CREDITS": "60"}
    reread_settings()
    assert run_mode() == "replay", "every credit left is the reserve visitors may not spend"


def test_resume_rechecks_but_never_upgrades_a_saved_data_run(valid_env):
    go_live()
    assert (run_mode("live"), run_mode("replay")) == ("live", "replay")
    os.environ["ALLOW_LIVE_MODE"] = "false"
    reread_settings()
    assert run_mode("live") == "replay", "switched off mid-run: saved data, not a 403"


def test_samples_say_when_live_search_is_on(client, install_models):
    install_models([CLEAR, PLAN])
    assert client.get("/samples").json()["live"] is False
    go_live()
    assert client.get("/samples").json()["live"] is True
    run = client.post("/runs", json={"request": "Data Analyst, Bangalore"}).json()["id"]
    report = client.get("/runs/" + run).json()
    assert (report["mode"], report["pause"]["kind"]) == ("live", "approve_plan")


def test_limit_resets(tmp_path):
    now = [100.0]
    db = Journal(tmp_path / "limit.sqlite", clock=lambda: now[0])
    db.limit("a", 1)
    with pytest.raises(HTTPException) as e:
        db.limit("a", 1)
    assert e.value.status_code == 429
    db.limit("b", 1)
    now[0] += 60
    db.limit("a", 1)


def test_replay_even_when_cli_live(client, install_models, monkeypatch):
    monkeypatch.setenv("ADZUNA_MODE", "live")
    install_models([CLEAR, PLAN])
    key = client.post("/runs", json={"request": "Data Analyst, Bangalore"}).json()["id"]
    url = "/runs/" + key
    pause = client.get(url).json()["pause"]
    assert pause["payload"]["recordings"]["nothing_recorded"]
    assert (
        client.post(url + "/resume", json={"pause_id": pause["id"], "value": "cancel"}).status_code
        == 202
    )
    assert client.get(url).json()["status"] == "cancelled"


def test_refine_uses_approved_store_snapshot_and_raw_message(client, install_models, fake_search):
    shutil.copytree(Path(__file__).parent / "fixtures", "tests/fixtures")
    fake_search(32, 35)

    def run(body):
        key = client.post("/runs", json=body).json()["id"]
        url = "/runs/" + key
        current = client.get(url).json()
        assert current["pause"]["kind"] == "approve_plan"
        reply = {"pause_id": current["pause"]["id"], "value": "approve"}
        assert client.post(url + "/resume", json=reply).status_code == 202
        return client.get(url).json()

    install_models([CLEAR, PLAN, search(), *EXTRACTION])
    first = run({"request": "Data Analyst, Bangalore"})
    model, _ = install_models([CLEAR, PLAN, search(), *EXTRACTION])
    second = run({"request": "focus on pay", "previous": first["id"]})
    assert "Earlier approved fields" in str(model.prompts[0])
    assert second["request"]["raw_text"] == "focus on pay"
    assert second["metrics"]["previous"]["count"] == 32
    assert "32 to 35" in second["markdown"]
    assert any(t.get("space") == "followups" and t.get("hit") for t in second["trace"])
    with TestClient(client.app) as visitor:
        assert (
            visitor.post("/runs", json={"previous": first["id"], "request": "new"}).status_code
            == 404
        )


def test_unrecorded_edit_stays_at_pause(client, install_models, fake_search):
    install_models([CLEAR, PLAN])
    jobs = fake_search()
    key = client.post("/runs", json={"request": "Data Analyst, Bangalore"}).json()["id"]
    url = "/runs/" + key
    pause = client.get(url).json()["pause"]
    bad = client.post(
        url + "/resume", json={"pause_id": pause["id"], "value": {"location": "Pune"}}
    )
    assert bad.status_code == 422
    assert bad.json()["detail"]["nothing_recorded"]
    assert client.get(url).json()["pause"]["id"] == pause["id"]
    assert not jobs.searches


def test_failed_analysis_pauses_with_the_ads_and_retries_without_a_search(
    client, install_models, fake_search
):
    jobs = fake_search(30)
    busy = Exception("Error code: 429 - rate limit reached")
    install_models([CLEAR, PLAN, search(), busy, *EXTRACTION], [busy])
    key = client.post("/runs", json={"request": "Data Analyst, Bangalore"}).json()["id"]
    url = "/runs/" + key
    plan = client.get(url).json()["pause"]
    client.post(url + "/resume", json={"pause_id": plan["id"], "value": "approve"})
    pause = client.get(url).json()["pause"]
    assert pause["kind"] == "analysis_failed"
    assert len(pause["payload"]["ads"]) == 30
    wrong = client.post(url + "/resume", json={"pause_id": pause["id"], "value": "approve"})
    assert wrong.status_code == 422
    retry = client.post(url + "/resume", json={"pause_id": pause["id"], "value": "retry"})
    assert retry.status_code == 202
    assert client.get(url).json()["status"] == "complete"
    assert len(jobs.searches) == 1, "the retry reused the saved ads"


def test_resume_clears_the_pause_before_the_first_worker_event(tmp_path):
    journal = Journal(tmp_path / "api.sqlite")
    journal.create("a", "owner", "replay", "Analyst")
    journal.publish("a", {"type": "pause", "id": "p"}, {"pause": {"id": "p"}})
    paused = journal.get("a", "owner")
    journal.claim("a", "p")
    running = journal.get("a", "owner")
    assert running["result"] is None
    assert running["state"] == "running"
    journal.publish("a", {"type": "complete"})
    assert [e["type"] for _, e in journal.since("a", paused["cursor"])] == ["complete"]


def test_recheck_after_every_edit_is_read_only(client, install_models, fake_search):
    shutil.copytree(Path(__file__).parent / "fixtures", "tests/fixtures")
    install_models([CLEAR, PLAN])
    jobs = fake_search()
    url = "/runs/" + client.post("/runs", json={"request": "Data Analyst, Bangalore"}).json()["id"]
    pause = client.get(url).json()["pause"]
    for place, missing in [("Pune", True), ("Bangalore", False)]:
        data = {"pause_id": pause["id"], "value": {"location": place}}
        response = client.post(url + "/recordings", json=data)
        assert response.json()["recordings"]["nothing_recorded"] is missing
    assert client.get(url).json()["pause"] == pause
    assert not jobs.searches


def test_clarify_chips_cover_each_named_choice_and_region(client, install_models):
    from tests.test_graph import assessment

    parsed = assessment(False, location="Texas", location_scope="region", country_code="us")
    choices = ["Mechanical Engineer", "Civil Engineer", "Software Engineer"]
    parsed["questions"] = [{"about": "role", "text": "Which engineer?", "options": choices}]
    install_models([parsed, PLAN])
    url = "/runs/" + client.post("/runs", json={"request": "Engineer, Texas"}).json()["id"]
    pause = client.get(url).json()["pause"]
    questions = pause["payload"]["questions"]
    options = pause["payload"]["options"]
    assert questions[0].split("? ")[1].split(" · ") == options[0] == choices
    assert questions[1] == "Whole state, or a specific city?"
    assert options[1] == ["Austin", "Houston", "Dallas", "Whole state"]
    assert pause["topics"] == ["role", "location"]


def test_pause_heading_never_uses_the_raw_request(client, install_models):
    from tests.test_graph import assessment

    install_models([assessment(False, ["Country?"], role="CEO")])
    raw = "please find me a CEO urgently"
    url = "/runs/" + client.post("/runs", json={"request": raw}).json()["id"]
    saved = client.get(url).json()
    assert saved["title"] == saved["pause"]["title"] == "CEO · location needed"
    assert saved["history"][0]["text"] == raw


def test_remove_default_rechecks_intake_and_delete_one_preserves_others(client, install_models):
    install_models([CLEAR, PLAN, VAGUE, PLAN])
    client.post("/runs", json={"request": "Always hire senior Data Analyst in India"})
    assert client.get("/prefs").json()["prefs"] == {"country_code": "in", "seniority": "senior"}
    after = client.delete("/prefs/prefs?key=seniority").json()
    assert after["prefs"] == {"country_code": "in"}
    url = "/runs/" + client.post("/runs", json={"request": "Data Analyst"}).json()["id"]
    pause = client.get(url).json()["pause"]
    assert pause["payload"]["saved"] == {"country_code": "India"}
    response = client.post(
        url + "/resume", json={"pause_id": pause["id"], "value": {"remove_default": "country_code"}}
    )
    assert response.status_code == 202
    assert client.get(url).json()["pause"]["kind"] == "clarify"
    assert client.get("/prefs").json()["prefs"] == {}


def test_one_off_answers_and_refinements_never_create_defaults(client, install_models):
    install_models([VAGUE, CLEAR, PLAN])
    url = "/runs/" + client.post("/runs", json={"request": "Data Analyst"}).json()["id"]
    pause = client.get(url).json()["pause"]
    assert (
        client.post(url + "/resume", json={"pause_id": pause["id"], "value": ["India"]}).status_code
        == 202
    )
    assert client.get("/prefs").json() == {"prefs": {}, "clarifications": {}}


@pytest.mark.parametrize(
    ("state", "cities"),
    [
        ("Karnataka", ["Bangalore", "Mysore", "Mangalore"]),
        ("California", ["San Francisco", "Los Angeles", "San Diego"]),
    ],
)
def test_region_chips_narrow_to_a_city_in_one_answer(client, install_models, state, cities):
    install_models([CLEAR, CLEAR, PLAN])
    url = "/runs/" + client.post("/runs", json={"request": f"Data Analyst, {state}"}).json()["id"]
    pause = client.get(url).json()["pause"]
    assert pause["payload"]["options"] == [[*cities, "Whole state"]]
    assert (
        client.post(
            url + "/resume", json={"pause_id": pause["id"], "value": [cities[1]]}
        ).status_code
        == 202
    )
    plan = client.get(url).json()["pause"]["payload"]["plan"]
    assert (plan["location"], plan["location_scope"]) == (cities[1], "city")


def test_remember_toggle_is_scoped_to_the_answer(client, install_models):
    install_models([VAGUE, CLEAR, PLAN])
    url = "/runs/" + client.post("/runs", json={"request": "Senior Data Analyst"}).json()["id"]
    pause = client.get(url).json()["pause"]
    body = {"pause_id": pause["id"], "value": ["India"], "remember": True}
    assert client.post(url + "/resume", json=body).status_code == 202
    assert client.get("/prefs").json()["prefs"] == {"country_code": "in"}
    assert client.delete("/prefs").json() == {"prefs": {}, "clarifications": {}}


def test_gallery_never_falls_back_to_literal_matching(client):
    fixture = Path(__file__).parent / "fixtures" / "adzuna"
    shutil.copytree(fixture, "tests/fixtures/adzuna")
    key = client.get("/samples").json()["samples"][0]["id"]
    assert client.get("/samples/" + key).status_code == 422


def test_a_visitors_live_run_gets_a_permit_and_one_over_the_cap_uses_saved_data(
    client, install_models
):
    """13 Dec 2026, Render: the web API never asked for a permit, so every visitor's live
    search was refused before any call and ended 'no job source returned a posting'."""
    from scout.sources.public import get_public_live

    install_models([CLEAR, PLAN, CLEAR, PLAN])
    go_live()
    first = client.post("/runs", json={"request": "Data Analyst, Bangalore"}).json()
    assert first["mode"] == "live"
    assert get_public_live().ledger.has_permit(first["id"])

    second = client.post("/runs", json={"request": "Data Analyst, Pune"}).json()
    assert second["mode"] == "replay", "1 live run per visitor per hour (the default cap)"
    assert not get_public_live().ledger.has_permit(second["id"])
    assert client.get("/runs/" + second["id"]).json()["mode"] == "replay"
