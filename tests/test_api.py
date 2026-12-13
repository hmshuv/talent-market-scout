"""Run the real graph behind HTTP, with fake models and offline sources."""

import json
import shutil
from pathlib import Path

import pytest
from api.journal import Journal
from api.main import create_app
from fastapi import HTTPException
from fastapi.testclient import TestClient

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
    tips = sample["brief"]["recommendations"]["ad_tips"]
    assert all(tip["key"] != "tip.state_work_mode" for tip in tips)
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


def test_live_switch_cannot_be_overridden(client):
    assert client.post("/runs", json={"mode": "live", "request": "test"}).status_code == 403
    assert client.post("/runs", json={"owner_mode": True, "request": "test"}).status_code == 422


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
