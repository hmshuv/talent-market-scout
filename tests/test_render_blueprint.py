"""The Render blueprint cannot spend job-API budgets or carry a secret."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from scout.config import get_public_live_settings, get_settings

BLUEPRINT = Path(__file__).parent.parent / "render.yaml"


def _service() -> dict[str, Any]:
    services: list[dict[str, Any]] = yaml.safe_load(BLUEPRINT.read_text())["services"]
    assert len(services) == 1, "one worker, one ledger"
    return services[0]


def _env() -> dict[str, Any]:
    return {item["key"]: item.get("value") for item in _service()["envVars"]}


def test_free_docker_service_with_a_health_check() -> None:
    service = _service()
    assert (service["runtime"], service["plan"], service["healthCheckPath"]) == (
        "docker", "free", "/health",
    )  # fmt: skip


def test_visitors_get_capped_live_search_and_never_the_owners_limits() -> None:
    env = _env()
    assert (env["ALLOW_LIVE_MODE"], env["OWNER_MODE"]) == ("true", "false")
    assert env["ADZUNA_MODE"] == env["JSEARCH_MODE"] == "replay", "the CLI default in the image"
    assert (env["PUBLIC_LIVE_MAX_RUNS_PER_DAY"], env["PUBLIC_LIVE_MAX_PAGES_PER_RUN"]) == ("5", "3")
    assert env["PUBLIC_LIVE_PER_IP_PER_HOUR"] == env["PUBLIC_LIVE_MAX_RUNS_PER_DAY"], (
        "behind Render's proxy every visitor shares one address"
    )


def test_secrets_are_entered_in_the_dashboard_not_committed() -> None:
    for item in _service()["envVars"]:
        if item["key"].endswith(("_KEY", "_ID", "_TOKEN")):
            assert item.get("sync") is False, item["key"]
            assert "value" not in item, item["key"]


def test_the_blueprint_settings_load_once_model_keys_are_added(monkeypatch: Any) -> None:
    for key, value in _env().items():
        if value is not None:
            monkeypatch.setenv(key, value)
    monkeypatch.setenv("GOOGLE_API_KEY", "dashboard-secret")
    monkeypatch.setenv("GROQ_API_KEY", "dashboard-secret")
    get_settings.cache_clear()
    get_public_live_settings.cache_clear()
    assert get_settings().llm_requests_per_minute == 10
    assert get_public_live_settings().public_live_max_runs_per_day == 5


def test_every_key_the_deployment_guide_names_is_in_the_blueprint() -> None:
    keys = {item["key"] for item in _service()["envVars"]}
    assert {
        "GOOGLE_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY", "JSEARCH_API_KEY",
        "ADZUNA_APP_ID", "ADZUNA_APP_KEY",
        "ALLOW_LIVE_MODE", "LLM_REQUESTS_PER_MINUTE", "LLM_MAX_CONCURRENT_CALLS",
    } <= keys  # fmt: skip
