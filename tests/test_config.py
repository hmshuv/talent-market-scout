"""Tests for scout.config: settings, the model factory and structured_call.

All offline: settings come from monkeypatched environment variables or a temporary .env,
and LLMs are ScriptedChatModel fakes (see conftest.py).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from langchain_anthropic import ChatAnthropic
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI

from scout import config
from scout.config import (
    ATTEMPT_TIMEOUT_S,
    OPENROUTER_BASE_URL,
    OPENROUTER_MAX_OUTPUT_TOKENS,
    ConfigError,
    ModelSpec,
    Provider,
    Purpose,
    get_adzuna_settings,
    get_llm,
    get_settings,
    get_source_settings,
)
from tests.conftest import VALID_ENV

VALID_FAST = VALID_ENV["FAST_MODELS"]

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


def config_error_message() -> str:
    with pytest.raises(ConfigError) as info:
        get_settings()
    return str(info.value)


def test_valid_environment_loads(valid_env: dict[str, str]) -> None:
    settings = get_settings()
    assert [spec.label for spec in settings.chain("quality")] == [
        "anthropic:quality-model",
        "openai:fallback-model",
    ]
    assert settings.chain("fast")[0] == ModelSpec("anthropic", "fast-model")


def test_settings_are_cached(valid_env: dict[str, str]) -> None:
    assert get_settings() is get_settings()


def test_empty_environment_names_every_required_variable() -> None:
    message = config_error_message()
    for variable in ("FAST_MODELS", "QUALITY_MODELS"):
        assert f"{variable} is missing" in message
    assert ".env.example" in message


@pytest.mark.parametrize("variable", ["FAST_MODELS", "QUALITY_MODELS"])
def test_each_missing_variable_is_named(valid_env: dict[str, str], variable: str) -> None:
    del os.environ[variable]
    assert f"{variable} is missing" in config_error_message()


def test_blank_value_counts_as_missing(valid_env: dict[str, str]) -> None:
    """Copying .env.example leaves 'KEY=' lines; those must read as missing."""
    os.environ["QUALITY_MODELS"] = ""
    assert "QUALITY_MODELS is missing" in config_error_message()


def test_chain_keeps_order_spaces_and_slashes_in_model_names(valid_env: dict[str, str]) -> None:
    os.environ["QUALITY_MODELS"] = " google:gemini-3.8-flash , groq:openai/gpt-oss-120b "
    os.environ |= {"GOOGLE_API_KEY": "g", "GROQ_API_KEY": "k"}
    assert get_settings().chain("quality") == (
        ModelSpec("google", "gemini-3.8-flash"),
        ModelSpec("groq", "openai/gpt-oss-120b"),
    )


@pytest.mark.parametrize(
    ("value", "problem"),
    [
        ("gemini-3.8-flash", "FAST_MODELS: 'gemini-3.8-flash' must be provider:model"),
        ("google:", "FAST_MODELS: 'google:' must be provider:model"),
        ("mistral:large", "FAST_MODELS: unknown provider 'mistral' in 'mistral:large' (use"),
        ("openai:a,openai:a", "FAST_MODELS: a model is listed twice"),
    ],
)
def test_malformed_chain_is_named(valid_env: dict[str, str], value: str, problem: str) -> None:
    os.environ["FAST_MODELS"] = value
    assert problem in config_error_message()


def test_a_chain_with_no_keyed_model_names_every_key_to_set(valid_env: dict[str, str]) -> None:
    del os.environ["ANTHROPIC_API_KEY"]
    del os.environ["OPENAI_API_KEY"]
    message = config_error_message()
    assert (
        "FAST_MODELS has no model with an API key: ANTHROPIC_API_KEY is missing, "
        "OPENAI_API_KEY is missing"
    ) in message


def test_a_model_without_a_key_is_skipped_in_its_chain(valid_env: dict[str, str]) -> None:
    """An optional fallback (OpenRouter) can be listed before its key exists."""
    os.environ["QUALITY_MODELS"] = "anthropic:quality-model,openrouter:deepseek/deepseek-v4.1-flash"
    settings = get_settings()
    assert [spec.label for spec in settings.chain("quality")] == ["anthropic:quality-model"]
    assert settings.keyless() == ["openrouter:deepseek/deepseek-v4.1-flash"]


def test_all_problems_are_reported_in_one_message(valid_env: dict[str, str]) -> None:
    """A stranger with a half-filled .env should see every problem at once, not one per run."""
    del os.environ["QUALITY_MODELS"]
    del os.environ["ANTHROPIC_API_KEY"]
    del os.environ["OPENAI_API_KEY"]
    message = config_error_message()
    assert "QUALITY_MODELS is missing" in message
    assert "ANTHROPIC_API_KEY is missing" in message


def test_keys_for_unused_providers_are_optional(valid_env: dict[str, str]) -> None:
    assert get_settings().google_api_key is None


def test_a_one_model_chain_is_allowed(valid_env: dict[str, str]) -> None:
    os.environ["QUALITY_MODELS"] = "anthropic:quality-model"
    assert len(get_settings().chain("quality")) == 1


def test_config_error_hides_pydantic_traceback() -> None:
    with pytest.raises(ConfigError) as info:
        get_settings()
    assert info.value.__cause__ is None
    assert info.value.__suppress_context__ is True
    assert "errors.pydantic.dev" not in str(info.value)


def test_secrets_never_appear_in_errors_or_repr(valid_env: dict[str, str]) -> None:
    os.environ["FAST_MODELS"] = "mistral:x"  # force an error while every secret is set
    message = config_error_message()
    os.environ["FAST_MODELS"] = VALID_FAST
    get_settings.cache_clear()
    shown = message + repr(get_settings())
    for secret in ("sk-ant-test-secret", "sk-openai-test-secret"):
        assert secret not in shown


def test_dotenv_file_in_working_directory_is_read(tmp_path: Path) -> None:
    lines = [f"{name}={value}" for name, value in _minimal_env().items()]
    (tmp_path / ".env").write_text("\n".join(lines) + "\n")
    assert get_settings().chain("quality")[0].model == "from-dotenv"


def test_environment_variable_overrides_dotenv(tmp_path: Path) -> None:
    lines = [f"{name}={value}" for name, value in _minimal_env().items()]
    (tmp_path / ".env").write_text("\n".join(lines) + "\n")
    os.environ["QUALITY_MODELS"] = "google:from-environment"
    assert get_settings().chain("quality")[0].model == "from-environment"


def _minimal_env() -> dict[str, str]:
    return {
        "ADZUNA_APP_ID": "id",
        "ADZUNA_APP_KEY": "key",
        "FAST_MODELS": "google:lite",
        "QUALITY_MODELS": "google:from-dotenv",
        "GOOGLE_API_KEY": "g-key",
    }


def test_tracing_without_key_is_rejected(valid_env: dict[str, str]) -> None:
    os.environ["LANGSMITH_TRACING"] = "true"
    assert "LANGSMITH_API_KEY is missing" in config_error_message()


def test_tracing_settings_are_exported_for_langsmith(tmp_path: Path) -> None:
    """LangSmith reads os.environ only, so values from .env must be exported."""
    env = _minimal_env() | {"LANGSMITH_TRACING": "true", "LANGSMITH_API_KEY": "ls-key"}
    (tmp_path / ".env").write_text("\n".join(f"{k}={v}" for k, v in env.items()) + "\n")
    get_settings()
    assert os.environ["LANGSMITH_TRACING"] == "true"
    assert os.environ["LANGSMITH_API_KEY"] == "ls-key"


def test_tracing_is_not_exported_when_disabled(valid_env: dict[str, str]) -> None:
    os.environ["LANGSMITH_API_KEY"] = "ls-key"
    get_settings()
    assert "LANGSMITH_TRACING" not in os.environ


# ---------------------------------------------------------------------------
# AdzunaSettings
# ---------------------------------------------------------------------------


def test_adzuna_defaults_are_safe_for_a_25_call_key() -> None:
    """Replay by default: no run spends quota unless live mode is chosen explicitly."""
    adzuna = get_adzuna_settings()
    assert adzuna.adzuna_mode == "replay"
    assert (adzuna.adzuna_call_budget, adzuna.adzuna_max_calls_per_run) == (25, 6)
    assert adzuna.adzuna_cache_ttl_hours == 168
    assert adzuna.secrets == []


def test_live_mode_requires_both_adzuna_keys() -> None:
    os.environ["ADZUNA_MODE"] = "live"
    with pytest.raises(ConfigError) as info:
        get_adzuna_settings()
    for variable in ("ADZUNA_APP_ID", "ADZUNA_APP_KEY"):
        assert f"{variable} is missing (required because ADZUNA_MODE=live)" in str(info.value)


def test_live_mode_with_keys_exposes_secrets_for_scrubbing() -> None:
    os.environ |= {"ADZUNA_MODE": "live", "ADZUNA_APP_ID": "id-1", "ADZUNA_APP_KEY": "key-1"}
    assert get_adzuna_settings().secrets == ["id-1", "key-1"]


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        ("ADZUNA_MODE", "record"),
        ("ADZUNA_CALL_BUDGET", "-1"),
        ("ADZUNA_MAX_CALLS_PER_RUN", "-1"),
        ("ADZUNA_CACHE_TTL_HOURS", "-5"),
    ],
)
def test_invalid_adzuna_setting_is_named(variable: str, value: str) -> None:
    os.environ[variable] = value
    with pytest.raises(ConfigError, match=f"{variable}:"):
        get_adzuna_settings()


def test_adzuna_settings_do_not_need_llm_keys() -> None:
    """scout-budget and replay runs must work before any LLM key is configured."""
    assert get_adzuna_settings().adzuna_mode == "replay"


# ---------------------------------------------------------------------------
# Setup check: python -m scout.config
# ---------------------------------------------------------------------------


def test_main_reports_ok(valid_env: dict[str, str], capsys: pytest.CaptureFixture[str]) -> None:
    assert config.main() == 0
    out = capsys.readouterr().out
    assert "Configuration OK" in out
    assert "Quality: anthropic:quality-model > openai:fallback-model" in out
    assert "Sources: Adzuna (replay)." in out


def test_only_enabled_sources_are_checked(capsys: pytest.CaptureFixture[str]) -> None:
    """A live source without its key stops the run; a disabled one is not checked."""
    os.environ |= {"JSEARCH_MODE": "live", "SOURCES": "adzuna,jsearch"}
    assert config.main() == 2
    assert "JSEARCH_API_KEY is missing" in capsys.readouterr().err
    os.environ["SOURCES"] = "adzuna"
    get_source_settings.cache_clear()
    assert "JSEARCH_API_KEY" not in "\n".join(config.config_problems())


def test_an_unknown_source_is_a_config_problem() -> None:
    os.environ["SOURCES"] = "adzuna,monster"
    assert "SOURCES: unknown source 'monster' (use adzuna, jsearch)" in config.config_problems()


def test_main_merges_problems_from_every_settings_class(
    capsys: pytest.CaptureFixture[str],
) -> None:
    os.environ["ADZUNA_MODE"] = "live"
    assert config.main() == 2
    err = capsys.readouterr().err
    assert "FAST_MODELS is missing" in err
    assert "ADZUNA_APP_KEY is missing" in err
    assert err.count("Configuration problem") == 1


def test_main_prints_problem_and_exits_2(capsys: pytest.CaptureFixture[str]) -> None:
    assert config.main() == 2
    err = capsys.readouterr().err
    assert "FAST_MODELS is missing" in err
    assert ".env.example" in err


def test_module_entry_point_prints_message_not_traceback(tmp_path: Path) -> None:
    """End to end in a real process: a missing key is one clear message, never a stack trace."""
    result = subprocess.run(
        [sys.executable, "-m", "scout.config"],
        cwd=tmp_path,
        env=dict(os.environ),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 2
    assert "FAST_MODELS is missing" in result.stderr
    assert "Traceback" not in result.stderr


# ---------------------------------------------------------------------------
# get_llm
# ---------------------------------------------------------------------------

PROVIDER_CASES = [
    ("anthropic", "ANTHROPIC_API_KEY", ChatAnthropic, "anthropic_api_key"),
    ("openai", "OPENAI_API_KEY", ChatOpenAI, "openai_api_key"),
    ("google", "GOOGLE_API_KEY", ChatGoogleGenerativeAI, "google_api_key"),
    ("groq", "GROQ_API_KEY", ChatGroq, "groq_api_key"),
    ("openrouter", "OPENROUTER_API_KEY", ChatOpenAI, "openai_api_key"),
]
TIMEOUT_ATTRS = {
    ChatAnthropic: "default_request_timeout",
    ChatOpenAI: "request_timeout",
    ChatGoogleGenerativeAI: "timeout",
    ChatGroq: "request_timeout",
}


@pytest.mark.parametrize(("provider", "key_var", "cls", "key_attr"), PROVIDER_CASES)
def test_get_llm_builds_each_provider(
    valid_env: dict[str, str], provider: Provider, key_var: str, cls: type[Any], key_attr: str
) -> None:
    os.environ |= {"FAST_MODELS": f"{provider}:m-1", key_var: "secret-1"}
    llm = get_llm(ModelSpec(provider, "m-1"))
    assert type(llm) is cls
    assert getattr(llm, "model", None) == "m-1" or getattr(llm, "model_name", None) == "m-1"
    assert getattr(llm, key_attr).get_secret_value() == "secret-1"
    assert llm.max_retries == 0, "the next model is the retry"  # type: ignore[attr-defined]
    assert getattr(llm, TIMEOUT_ATTRS[cls]) == ATTEMPT_TIMEOUT_S["fast"]


@pytest.mark.parametrize(("provider", "key_var", "cls", "key_attr"), PROVIDER_CASES)
def test_the_provider_is_told_the_attempt_limit(
    valid_env: dict[str, str], provider: Provider, key_var: str, cls: type[Any], key_attr: str
) -> None:
    os.environ |= {"FAST_MODELS": f"{provider}:m-1", key_var: "secret-1"}
    llm = get_llm(ModelSpec(provider, "m-1"), ATTEMPT_TIMEOUT_S["quality"])
    assert getattr(llm, TIMEOUT_ATTRS[cls]) == ATTEMPT_TIMEOUT_S["quality"]


@pytest.mark.parametrize(
    ("purpose", "reasoning"), [("fast", {"enabled": False}), ("quality", {"effort": "low"})]
)
def test_openrouter_routes_to_hosts_honouring_the_schema_with_capped_output(
    valid_env: dict[str, str], purpose: Purpose, reasoning: dict[str, Any]
) -> None:
    os.environ |= {"OPENROUTER_API_KEY": "sk-or-test"}
    llm = get_llm(ModelSpec("openrouter", "deepseek/deepseek-v4.1-flash"), 30.0, purpose)
    assert isinstance(llm, ChatOpenAI)
    assert llm.openai_api_base == OPENROUTER_BASE_URL
    assert llm.max_tokens == OPENROUTER_MAX_OUTPUT_TOKENS
    assert llm.extra_body == {"provider": {"require_parameters": True}, "reasoning": reasoning}


def test_groq_gpt_oss_uses_low_reasoning_effort(valid_env: dict[str, str]) -> None:
    """Reasoning tokens count against Groq's free per-minute token limit."""
    os.environ |= {"QUALITY_MODELS": "groq:openai/gpt-oss-120b", "GROQ_API_KEY": "gsk-test"}
    llm = get_llm(ModelSpec("groq", "openai/gpt-oss-120b"))
    assert isinstance(llm, ChatGroq)
    assert llm.reasoning_effort == "low"
    # ChatGroq 1.2.1 normalises an explicit zero during model validation.
    assert llm.temperature in (0, 1e-8)


@pytest.mark.parametrize("model", ["gemini-3.5-flash-lite", "gemini-3.8-flash"])
def test_fixed_sampling_models_omit_temperature(model: str) -> None:
    assert not config.supports_temperature(ModelSpec("google", model))


@pytest.mark.parametrize(
    ("model", "level"), [("gemini-3.8-flash", "low"), ("gemini-2.5-flash", None)]
)
def test_gemini_3_uses_low_thinking_level(
    valid_env: dict[str, str], model: str, level: str | None
) -> None:
    """Measured: default thinking made a 3-posting extraction take 87s; low took 21s."""
    os.environ |= {"QUALITY_MODELS": f"google:{model}", "GOOGLE_API_KEY": "g"}
    assert get_llm(ModelSpec("google", model)).reasoning_effort == level  # type: ignore[attr-defined]


def test_other_groq_models_keep_default_reasoning(valid_env: dict[str, str]) -> None:
    os.environ |= {"QUALITY_MODELS": "groq:llama-x", "GROQ_API_KEY": "k"}
    assert get_llm(ModelSpec("groq", "llama-x")).reasoning_effort is None  # type: ignore[attr-defined]


def test_pacing_and_batching_defaults(valid_env: dict[str, str]) -> None:
    os.environ.pop("LLM_REQUESTS_PER_MINUTE")
    settings = get_settings()
    assert settings.llm_requests_per_minute == 10
    assert settings.llm_max_concurrent_calls == 2
    assert settings.groq_max_request_tokens == 6000


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        ("LLM_REQUESTS_PER_MINUTE", "-1"),
        ("LLM_MAX_CONCURRENT_CALLS", "0"),
        ("GROQ_MAX_REQUEST_TOKENS", "100"),
    ],
)
def test_invalid_pacing_settings_are_named(
    valid_env: dict[str, str], variable: str, value: str
) -> None:
    os.environ[variable] = value
    assert f"{variable}:" in config_error_message()


@pytest.mark.parametrize(("value", "ok"), [("0", False), ("1", True), ("50", True), ("51", False)])
def test_extract_batch_size_bounds(valid_env: dict[str, str], value: str, ok: bool) -> None:
    """Adzuna pages hold 50 postings; a batch never needs to be larger."""
    os.environ["EXTRACT_BATCH_SIZE"] = value
    if ok:
        assert get_settings().extract_batch_size == int(value)
    else:
        assert "EXTRACT_BATCH_SIZE:" in config_error_message()


def test_get_llm_is_cached_per_spec_and_attempt_limit(valid_env: dict[str, str]) -> None:
    spec = ModelSpec("anthropic", "quality-model")
    assert get_llm(spec) is get_llm(spec)
    assert get_llm(spec) is not get_llm(spec, ATTEMPT_TIMEOUT_S["quality"])
