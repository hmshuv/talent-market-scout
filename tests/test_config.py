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
    LLM_SDK_MAX_RETRIES,
    LLM_TIMEOUT_S,
    QUALITY_PRIMARY_TIMEOUT_S,
    ConfigError,
    get_adzuna_settings,
    get_llm,
    get_settings,
)

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


def config_error_message() -> str:
    with pytest.raises(ConfigError) as info:
        get_settings()
    return str(info.value)


def test_valid_environment_loads(valid_env: dict[str, str]) -> None:
    settings = get_settings()
    assert settings.primary_for("quality").label == "anthropic:quality-model"
    assert settings.fallback is not None
    assert settings.fallback.label == "openai:fallback-model"


def test_settings_are_cached(valid_env: dict[str, str]) -> None:
    assert get_settings() is get_settings()


def test_empty_environment_names_every_required_variable() -> None:
    message = config_error_message()
    for variable in ("LLM_PROVIDER", "FAST_MODEL", "QUALITY_MODEL"):
        assert f"{variable} is missing" in message
    assert ".env.example" in message


@pytest.mark.parametrize("variable", ["LLM_PROVIDER", "FAST_MODEL", "QUALITY_MODEL"])
def test_each_missing_variable_is_named(valid_env: dict[str, str], variable: str) -> None:
    del os.environ[variable]
    assert f"{variable} is missing" in config_error_message()


def test_blank_value_counts_as_missing(valid_env: dict[str, str]) -> None:
    """Copying .env.example leaves 'KEY=' lines; those must read as missing."""
    os.environ["QUALITY_MODEL"] = ""
    assert "QUALITY_MODEL is missing" in config_error_message()


def test_missing_key_for_primary_provider_is_named_with_reason(valid_env: dict[str, str]) -> None:
    del os.environ["ANTHROPIC_API_KEY"]
    message = config_error_message()
    assert "ANTHROPIC_API_KEY is missing (required because LLM_PROVIDER=anthropic)" in message


def test_missing_key_for_fallback_provider_is_named_with_reason(valid_env: dict[str, str]) -> None:
    del os.environ["OPENAI_API_KEY"]
    message = config_error_message()
    assert "OPENAI_API_KEY is missing (required because FALLBACK_PROVIDER=openai)" in message


def test_all_problems_are_reported_in_one_message(valid_env: dict[str, str]) -> None:
    """A stranger with a half-filled .env should see every problem at once, not one per run."""
    del os.environ["QUALITY_MODEL"]
    del os.environ["ANTHROPIC_API_KEY"]
    message = config_error_message()
    assert "QUALITY_MODEL is missing" in message
    assert "ANTHROPIC_API_KEY is missing" in message


def test_keys_for_unused_providers_are_optional(valid_env: dict[str, str]) -> None:
    assert get_settings().google_api_key is None


def test_unknown_provider_is_rejected_with_allowed_values(valid_env: dict[str, str]) -> None:
    os.environ["LLM_PROVIDER"] = "mistral"
    message = config_error_message()
    assert "LLM_PROVIDER:" in message
    assert "'anthropic', 'openai', 'google' or 'groq'" in message


def test_half_configured_fallback_is_rejected(valid_env: dict[str, str]) -> None:
    del os.environ["FALLBACK_MODEL"]
    assert "FALLBACK_PROVIDER and FALLBACK_MODEL must be set together" in config_error_message()


def test_fallback_is_optional(valid_env: dict[str, str]) -> None:
    del os.environ["FALLBACK_PROVIDER"], os.environ["FALLBACK_MODEL"]
    assert get_settings().fallback is None


def test_config_error_hides_pydantic_traceback() -> None:
    with pytest.raises(ConfigError) as info:
        get_settings()
    assert info.value.__cause__ is None
    assert info.value.__suppress_context__ is True
    assert "errors.pydantic.dev" not in str(info.value)


def test_secrets_never_appear_in_errors_or_repr(valid_env: dict[str, str]) -> None:
    os.environ["LLM_PROVIDER"] = "mistral"  # force an error while every secret is set
    message = config_error_message()
    os.environ["LLM_PROVIDER"] = "anthropic"
    get_settings.cache_clear()
    shown = message + repr(get_settings())
    for secret in ("sk-ant-test-secret", "sk-openai-test-secret"):
        assert secret not in shown


def test_dotenv_file_in_working_directory_is_read(tmp_path: Path) -> None:
    lines = [f"{name}={value}" for name, value in _minimal_env().items()]
    (tmp_path / ".env").write_text("\n".join(lines) + "\n")
    assert get_settings().quality_model == "from-dotenv"


def test_environment_variable_overrides_dotenv(tmp_path: Path) -> None:
    lines = [f"{name}={value}" for name, value in _minimal_env().items()]
    (tmp_path / ".env").write_text("\n".join(lines) + "\n")
    os.environ["QUALITY_MODEL"] = "from-environment"
    assert get_settings().quality_model == "from-environment"


def _minimal_env() -> dict[str, str]:
    return {
        "ADZUNA_APP_ID": "id",
        "ADZUNA_APP_KEY": "key",
        "LLM_PROVIDER": "google",
        "FAST_MODEL": "lite",
        "QUALITY_MODEL": "from-dotenv",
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
    assert "anthropic:quality-model" in out


def test_main_merges_problems_from_every_settings_class(
    capsys: pytest.CaptureFixture[str],
) -> None:
    os.environ["ADZUNA_MODE"] = "live"
    assert config.main() == 2
    err = capsys.readouterr().err
    assert "LLM_PROVIDER is missing" in err
    assert "ADZUNA_APP_KEY is missing" in err
    assert err.count("Configuration problem") == 1


def test_main_prints_problem_and_exits_2(capsys: pytest.CaptureFixture[str]) -> None:
    assert config.main() == 2
    err = capsys.readouterr().err
    assert "LLM_PROVIDER is missing" in err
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
    assert "LLM_PROVIDER is missing" in result.stderr
    assert "Traceback" not in result.stderr


# ---------------------------------------------------------------------------
# get_llm
# ---------------------------------------------------------------------------

PROVIDER_CASES = [
    ("anthropic", "ANTHROPIC_API_KEY", ChatAnthropic, "anthropic_api_key"),
    ("openai", "OPENAI_API_KEY", ChatOpenAI, "openai_api_key"),
    ("google", "GOOGLE_API_KEY", ChatGoogleGenerativeAI, "google_api_key"),
    ("groq", "GROQ_API_KEY", ChatGroq, "groq_api_key"),
]


@pytest.mark.parametrize(("provider", "key_var", "cls", "key_attr"), PROVIDER_CASES)
def test_get_llm_builds_the_configured_provider(
    valid_env: dict[str, str], provider: str, key_var: str, cls: type[Any], key_attr: str
) -> None:
    os.environ |= {"LLM_PROVIDER": provider, "QUALITY_MODEL": "m-1", key_var: "secret-1"}
    os.environ["FAST_MODEL"] = "m-1"
    llm = get_llm("fast")
    assert type(llm) is cls
    assert getattr(llm, "model", None) == "m-1" or getattr(llm, "model_name", None) == "m-1"
    assert getattr(llm, key_attr).get_secret_value() == "secret-1"
    assert llm.max_retries == LLM_SDK_MAX_RETRIES  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("cls", "timeout_attr"),
    [
        (ChatAnthropic, "default_request_timeout"),
        (ChatOpenAI, "request_timeout"),
        (ChatGoogleGenerativeAI, "timeout"),
        (ChatGroq, "request_timeout"),
    ],
)
def test_get_llm_sets_request_timeout(
    valid_env: dict[str, str], cls: type[Any], timeout_attr: str
) -> None:
    provider, key_var = next((p, k) for p, k, c, _ in PROVIDER_CASES if c is cls)
    os.environ |= {"LLM_PROVIDER": provider, key_var: "secret"}
    assert getattr(get_llm("fast"), timeout_attr) == LLM_TIMEOUT_S
    get_llm.cache_clear()
    quality = get_llm("quality")
    assert getattr(quality, timeout_attr) == QUALITY_PRIMARY_TIMEOUT_S
    assert quality.max_retries == 0, "the fallback model is the retry"  # type: ignore[attr-defined]


def test_get_llm_builds_fallback(valid_env: dict[str, str]) -> None:
    llm = get_llm("quality", "fallback")
    assert isinstance(llm, ChatOpenAI)
    assert llm.model_name == "fallback-model"


def test_get_llm_fallback_without_configuration_is_a_config_error(
    valid_env: dict[str, str],
) -> None:
    del os.environ["FALLBACK_PROVIDER"], os.environ["FALLBACK_MODEL"]
    with pytest.raises(ConfigError) as info:
        get_llm("quality", "fallback")
    assert "set FALLBACK_PROVIDER and FALLBACK_MODEL" in str(info.value)
    assert ".env.example" in str(info.value)


def test_groq_gpt_oss_uses_low_reasoning_effort(valid_env: dict[str, str]) -> None:
    """Reasoning tokens count against Groq's free per-minute token limit."""
    os.environ |= {"FALLBACK_PROVIDER": "groq", "FALLBACK_MODEL": "openai/gpt-oss-120b"}
    os.environ["GROQ_API_KEY"] = "gsk-test"
    llm = get_llm("quality", "fallback")
    assert isinstance(llm, ChatGroq)
    assert llm.reasoning_effort == "low"


@pytest.mark.parametrize(
    ("model", "level"), [("gemini-3.8-flash", "low"), ("gemini-2.5-flash", None)]
)
def test_gemini_3_uses_low_thinking_level(
    valid_env: dict[str, str], model: str, level: str | None
) -> None:
    """Measured: default thinking made a 3-posting extraction take 87s; low took 21s."""
    os.environ |= {"LLM_PROVIDER": "google", "QUALITY_MODEL": model, "GOOGLE_API_KEY": "g"}
    assert get_llm("quality").reasoning_effort == level  # type: ignore[attr-defined]


def test_other_groq_models_keep_default_reasoning(valid_env: dict[str, str]) -> None:
    os.environ |= {"FALLBACK_PROVIDER": "groq", "FALLBACK_MODEL": "llama-x", "GROQ_API_KEY": "k"}
    assert get_llm("quality", "fallback").reasoning_effort is None  # type: ignore[attr-defined]


def test_groq_fallback_requires_its_key(valid_env: dict[str, str]) -> None:
    os.environ |= {"FALLBACK_PROVIDER": "groq", "FALLBACK_MODEL": "openai/gpt-oss-120b"}
    message = config_error_message()
    assert "GROQ_API_KEY is missing (required because FALLBACK_PROVIDER=groq)" in message


def test_pacing_and_batching_defaults(valid_env: dict[str, str]) -> None:
    os.environ.pop("LLM_MIN_SECONDS_BETWEEN_CALLS")
    settings = get_settings()
    assert settings.llm_min_seconds_between_calls == 6.0
    assert settings.llm_max_concurrent_calls == 2
    assert settings.fallback_max_batch_tokens == 6000


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        ("LLM_MIN_SECONDS_BETWEEN_CALLS", "-1"),
        ("LLM_MAX_CONCURRENT_CALLS", "0"),
        ("FALLBACK_MAX_BATCH_TOKENS", "100"),
    ],
)
def test_invalid_pacing_settings_are_named(
    valid_env: dict[str, str], variable: str, value: str
) -> None:
    os.environ[variable] = value
    assert f"{variable}:" in config_error_message()


def test_each_purpose_gets_its_own_primary_model(valid_env: dict[str, str]) -> None:
    """Extraction runs on a fast model, reasoning on a stronger one; both share the fallback."""
    assert get_llm("fast").model == "fast-model"  # type: ignore[attr-defined]
    assert get_llm("quality").model == "quality-model"  # type: ignore[attr-defined]
    assert get_llm("fast", "fallback") is not get_llm("quality", "fallback")


@pytest.mark.parametrize(("value", "ok"), [("0", False), ("1", True), ("50", True), ("51", False)])
def test_extract_batch_size_bounds(valid_env: dict[str, str], value: str, ok: bool) -> None:
    """Adzuna pages hold 50 postings; a batch never needs to be larger."""
    os.environ["EXTRACT_BATCH_SIZE"] = value
    if ok:
        assert get_settings().extract_batch_size == int(value)
    else:
        assert "EXTRACT_BATCH_SIZE:" in config_error_message()


def test_get_llm_is_cached_per_role(valid_env: dict[str, str]) -> None:
    assert get_llm("quality") is get_llm("quality")
    assert get_llm("quality") is not get_llm("quality", "fallback")
