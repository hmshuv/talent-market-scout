"""Shared fixtures. Every test runs offline, with a clean configuration and no real keys."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from unittest import mock

import pytest

from scout import config, llm
from scout.nodes import fetch
from scout.tools import adzuna, extraction_cache
from tests.fakes import FakeSearch, InstallModels, InstallSearch, Reply, ScriptedChatModel

# Tracing variables are scrubbed too: a developer's global LANGSMITH_TRACING=true must not
# make tests send traces over the network.
_SCRUBBED_ENV = [
    name.upper() for cls in (config.Settings, config.AdzunaSettings) for name in cls.model_fields
] + [
    "LANGCHAIN_TRACING_V2",
    "LANGCHAIN_API_KEY",
]

VALID_ENV = {
    "ADZUNA_APP_ID": "test-adzuna-id",
    "ADZUNA_APP_KEY": "test-adzuna-key",
    "LLM_PROVIDER": "anthropic",
    "FAST_MODEL": "fast-model",
    "QUALITY_MODEL": "quality-model",
    "FALLBACK_PROVIDER": "openai",
    "FALLBACK_MODEL": "fallback-model",
    "ANTHROPIC_API_KEY": "sk-ant-test-secret",
    "OPENAI_API_KEY": "sk-openai-test-secret",
    # Pacing is tested with a fake clock; real sleeps would only slow the suite.
    "LLM_MIN_SECONDS_BETWEEN_CALLS": "0",
}


@pytest.fixture(autouse=True)
def isolated_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """No test may read the developer's .env or keys, or leak settings into another test.

    chdir to an empty folder hides the real .env; patch.dict restores os.environ wholesale,
    including variables the code under test exports (e.g. LANGSMITH_*).
    """
    monkeypatch.chdir(tmp_path)
    with mock.patch.dict(os.environ):
        for name in _SCRUBBED_ENV:
            os.environ.pop(name, None)
        # Hold the real cached functions: a test may monkeypatch config.get_llm, and that
        # patch is still in place when this teardown runs.
        caches = (
            config.get_settings,
            config.get_adzuna_settings,
            config.get_llm,
            llm.get_pacer,
            adzuna.get_adzuna_client,
            extraction_cache.get_extraction_cache,
        )
        for cached in caches:
            cached.cache_clear()
        yield
        for cached in caches:
            cached.cache_clear()


@pytest.fixture
def valid_env() -> dict[str, str]:
    """A complete configuration: Anthropic primary, OpenAI fallback."""
    os.environ.update(VALID_ENV)
    return dict(VALID_ENV)


@pytest.fixture
def install_models(monkeypatch: pytest.MonkeyPatch, valid_env: dict[str, str]) -> InstallModels:
    """Replace get_llm with scripted primary and fallback models; returns both for assertions."""

    def install(
        primary: list[Reply], fallback: list[Reply] | None = None
    ) -> tuple[ScriptedChatModel, ScriptedChatModel]:
        models = {
            "primary": ScriptedChatModel(replies=list(primary)),
            "fallback": ScriptedChatModel(replies=list(fallback or [])),
        }
        monkeypatch.setattr(llm, "get_llm", lambda purpose, role="primary": models[role])
        return models["primary"], models["fallback"]

    return install


@pytest.fixture
def fake_search(monkeypatch: pytest.MonkeyPatch) -> InstallSearch:
    """Replace the fetch node's guarded Adzuna search with scripted outcomes (see FakeSearch)."""

    def install(*outcomes: int | adzuna.SearchResult) -> FakeSearch:
        search = FakeSearch(list(outcomes))
        monkeypatch.setattr(fetch, "_run_search", search)
        return search

    return install
