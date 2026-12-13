"""Shared fixtures. Every test runs offline, with a clean configuration and no real keys."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from unittest import mock

import pytest

from scout import config, llm, model_quota
from scout.nodes import fetch
from scout.sources import adzuna, jsearch, public, search
from scout.tools import extraction_cache
from tests.fakes import FakeSearch, InstallModels, InstallSearch, Reply, ScriptedChatModel

# Tracing variables are scrubbed too: a developer's global LANGSMITH_TRACING=true must not
# make tests send traces over the network.
_SCRUBBED_ENV = [
    name.upper()
    for cls in (
        config.Settings,
        config.AdzunaSettings,
        config.JSearchSettings,
        config.SourceSettings,
        config.UiSettings,
        config.PublicLiveSettings,
    )
    for name in cls.model_fields
] + [
    "LANGCHAIN_TRACING_V2",
    "LANGCHAIN_API_KEY",
]

VALID_ENV = {
    "ADZUNA_APP_ID": "test-adzuna-id",
    "ADZUNA_APP_KEY": "test-adzuna-key",
    # One source unless a test enables more: each source's own tests set SOURCES.
    "SOURCES": "adzuna",
    "FAST_MODELS": "anthropic:fast-model,openai:fallback-model",
    "QUALITY_MODELS": "anthropic:quality-model,openai:fallback-model",
    "ANTHROPIC_API_KEY": "sk-ant-test-secret",
    "OPENAI_API_KEY": "sk-openai-test-secret",
    # Pacing is tested with a fake clock; real sleeps would only slow the suite.
    "LLM_REQUESTS_PER_MINUTE": "0",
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
            config.get_jsearch_settings,
            config.get_source_settings,
            config.get_ui_settings,
            config.get_llm,
            llm.get_pacer,
            adzuna.get_adzuna_source,
            jsearch.get_jsearch_source,
            extraction_cache.get_extraction_cache,
            model_quota.get_quota_ledger,
            config.get_public_live_settings,
            public.get_public_live,
        )
        for cached in caches:
            cached.cache_clear()
        yield
        for cached in caches:
            cached.cache_clear()


@pytest.fixture
def valid_env() -> dict[str, str]:
    """A complete configuration: Anthropic first in each chain, then OpenAI."""
    os.environ.update(VALID_ENV)
    return dict(VALID_ENV)


@pytest.fixture
def install_models(monkeypatch: pytest.MonkeyPatch, valid_env: dict[str, str]) -> InstallModels:
    """Replace get_llm with one scripted model per chain position; returns them in order.

    Position, not name: the first model of either chain plays the first replies, and so on,
    so a test scripts "the first model fails, the second answers" for any purpose. A third
    list of replies needs a three-model chain in the environment.
    """

    def install(
        first: list[Reply], second: list[Reply] | None = None, *more: list[Reply]
    ) -> tuple[ScriptedChatModel, ...]:
        models = [ScriptedChatModel(replies=list(r or [])) for r in (first, second, *more)]

        def scripted(
            spec: config.ModelSpec, timeout: float = 0, purpose: str = ""
        ) -> ScriptedChatModel:
            settings = config.get_settings()
            for chain in (settings.fast_models, settings.quality_models):
                if spec in chain:
                    return models[chain.index(spec)]
            raise AssertionError(f"{spec.label} is in no chain")

        monkeypatch.setattr(llm, "get_llm", scripted)
        return tuple(models)

    return install


@pytest.fixture
def fake_search(monkeypatch: pytest.MonkeyPatch) -> InstallSearch:
    """Replace the fetch node's guarded Adzuna search with scripted outcomes (see FakeSearch)."""

    def install(*outcomes: int | search.SearchResult) -> FakeSearch:
        search = FakeSearch(list(outcomes))
        monkeypatch.setattr(fetch, "_run_search", search)
        return search

    return install
