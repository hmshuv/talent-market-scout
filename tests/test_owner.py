"""Owner unlock: one passcode, a signed 12-hour cookie, live search for that browser only."""

from __future__ import annotations

import os
from collections.abc import Iterator
from http.cookies import SimpleCookie
from pathlib import Path

import httpx
import pytest
from api import owner
from api.main import create_app
from api.service import admit
from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydantic import SecretStr
from tenacity import wait_none

from scout.config import JSearchSettings
from scout.sources.jsearch import JSearchClient
from scout.sources.public import PermitLedger, PublicLive, owner_run
from scout.sources.store import FixtureStore, ResponseCache

TOKEN = "correct-horse-battery-staple-42"


@pytest.fixture
def client() -> Iterator[TestClient]:
    """An https client, as the browser is in production: the cookie is Secure."""
    os.environ.update(OWNER_TOKEN=TOKEN, ALLOW_LIVE_MODE="true")
    with TestClient(create_app(), base_url="https://testserver") as c:
        yield c


def unlocked(client: TestClient) -> TestClient:
    assert client.post("/owner", json={"passcode": TOKEN}).status_code == 200
    return client


# ---------------------------------------------------------------------------
# Passcode and cookie
# ---------------------------------------------------------------------------
def test_only_the_configured_token_matches() -> None:
    token = SecretStr(TOKEN)
    assert owner.matches(TOKEN, token)
    assert not owner.matches(TOKEN[:-1], token)
    assert not owner.matches(TOKEN + "x", token)
    assert not owner.matches(TOKEN, None), "no token configured: nothing unlocks"
    assert not owner.matches("", None)


def test_a_cookie_is_valid_for_twelve_hours_and_cannot_be_forged_or_extended() -> None:
    token, now = SecretStr(TOKEN), 1_000_000.0
    cookie = owner.issue(token, clock=lambda: now)
    assert owner.verify(cookie, token, clock=lambda: now + owner.TTL_S - 1)
    assert not owner.verify(cookie, token, clock=lambda: now + owner.TTL_S)
    expiry, signature = cookie.split(".")
    assert not owner.verify(f"{int(expiry) + 3600}.{signature}", token, clock=lambda: now)
    assert not owner.verify(cookie, SecretStr(TOKEN + "-rotated"), clock=lambda: now)
    assert not owner.verify(cookie, None, clock=lambda: now)
    for junk in ("", ".", "abc.def", "9" * 40 + ".x", None):
        assert not owner.verify(junk, token, clock=lambda: now)


def test_a_short_owner_token_is_a_config_error(monkeypatch: pytest.MonkeyPatch) -> None:
    from scout.config import ConfigError, get_ui_settings

    monkeypatch.setenv("OWNER_TOKEN", "short")
    with pytest.raises(ConfigError, match="OWNER_TOKEN"):
        get_ui_settings()


# ---------------------------------------------------------------------------
# The HTTP surface
# ---------------------------------------------------------------------------
def test_the_right_passcode_sets_a_strict_secure_http_only_cookie(client: TestClient) -> None:
    response = client.post("/owner", json={"passcode": TOKEN})
    assert response.json() == {"owner": True}
    header = next(h for h in response.headers.get_list("set-cookie") if h.startswith(owner.COOKIE))
    cookie = SimpleCookie(header)[owner.COOKIE]
    assert cookie["httponly"]
    assert cookie["secure"]
    assert cookie["samesite"].lower() == "strict"
    assert cookie["max-age"] == str(owner.TTL_S)
    assert TOKEN not in header, "the token never leaves the server"


def test_live_is_off_without_the_cookie_whatever_allow_live_mode_says(
    client: TestClient,
) -> None:
    assert client.get("/samples").json()["live"] is False
    started = client.post("/runs", json={"mode": "live", "request": "Data Analyst, Bangalore"})
    assert started.status_code == 403
    assert unlocked(client).get("/samples").json()["live"] is True


def test_another_browser_stays_locked(client: TestClient) -> None:
    unlocked(client)
    with TestClient(client.app, base_url="https://testserver") as other:
        assert other.get("/samples").json()["live"] is False


def test_turning_off_owner_access_clears_the_cookie(client: TestClient) -> None:
    unlocked(client)
    assert client.delete("/owner").json() == {"owner": False}
    assert client.get("/samples").json()["live"] is False


def test_a_wrong_passcode_and_no_token_get_the_same_refusal(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    wrong = client.post("/owner", json={"passcode": "guess"})
    monkeypatch.delenv("OWNER_TOKEN")
    from scout.config import get_ui_settings

    get_ui_settings.cache_clear()
    with TestClient(create_app(Path("other")), base_url="https://testserver") as unset:
        none = unset.post("/owner", json={"passcode": "guess"})
    assert (wrong.status_code, wrong.json()) == (none.status_code, none.json())
    assert wrong.json() == {"detail": owner.WRONG}
    assert not any(h.startswith(owner.COOKIE) for h in wrong.headers.get_list("set-cookie"))


def test_wrong_attempts_are_rate_limited_per_address(client: TestClient) -> None:
    """Five wrong passcodes lock the address out, even for the right one."""
    unlocked(client)
    unlocked(client)
    for _ in range(owner.ATTEMPTS):
        assert client.post("/owner", json={"passcode": "guess"}).status_code == 401
    assert client.post("/owner", json={"passcode": TOKEN}).status_code == 429


def test_a_cross_site_unlock_is_refused(client: TestClient) -> None:
    response = client.post(
        "/owner", json={"passcode": TOKEN}, headers={"sec-fetch-site": "cross-site"}
    )
    assert response.status_code == 403


def test_health_makes_no_database_call(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    from api.journal import Journal

    def unavailable(self: Journal) -> None:
        raise AssertionError("health touched the database")

    monkeypatch.setattr(Journal, "db", unavailable)
    assert client.get("/health").json() == {"status": "ok"}


# ---------------------------------------------------------------------------
# Admission and the run itself
# ---------------------------------------------------------------------------
def test_live_admission_and_every_resume_need_the_owner() -> None:
    """admit runs on start and again on each resume: an expired cookie stops a paused run."""
    admit("replay", owner=False)
    with pytest.raises(HTTPException) as refused:
        admit("live", owner=False)
    assert refused.value.status_code == 403


def test_an_owner_run_has_no_visitor_caps(tmp_path: Path) -> None:
    settings = JSearchSettings(
        jsearch_mode="live", jsearch_api_key="k", jsearch_call_budget=61,
        jsearch_reserved_credits=60,
    )  # fmt: skip
    caps = PublicLive(frozenset({"jsearch"}), 3, PermitLedger(tmp_path / "permits.sqlite"))
    client = JSearchClient(
        settings, cache=ResponseCache(tmp_path / "j.sqlite", label="JSearch", window="month"),
        fixtures=FixtureStore(tmp_path / "f"), http=httpx.Client(), wait=wait_none(),
        public=caps,
    )  # fmt: skip
    assert client.live_call_blocker("run-1") is not None, "a visitor needs a permit"
    assert client.budget == 1, "a visitor never spends the reserve"
    token = owner_run.set(True)
    try:
        assert client.live_call_blocker("run-1") is None
        assert (client.budget, client.per_run_cap) == (61, settings.jsearch_max_pages_per_run)
    finally:
        owner_run.reset(token)
    assert client.public is caps, "the flag is request-local"
