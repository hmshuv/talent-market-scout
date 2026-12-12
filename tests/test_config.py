"""Tests for scout.config: settings, the model factory and structured_call.

All offline: settings come from monkeypatched environment variables or a temporary .env,
and LLMs are ScriptedChatModel fakes (see conftest.py).
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from scout import config
from scout.config import (
    LLM_SDK_MAX_RETRIES,
    LLM_TIMEOUT_S,
    ConfigError,
    StructuredCallError,
    get_adzuna_settings,
    get_llm,
    get_settings,
    structured_call,
)
from scout.schemas import ClarityAssessment
from tests.fakes import InstallModels

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


def config_error_message() -> str:
    with pytest.raises(ConfigError) as info:
        get_settings()
    return str(info.value)


def test_valid_environment_loads(valid_env: dict[str, str]) -> None:
    settings = get_settings()
    assert settings.primary.label == "anthropic:primary-model"
    assert settings.fallback is not None
    assert settings.fallback.label == "openai:fallback-model"


def test_settings_are_cached(valid_env: dict[str, str]) -> None:
    assert get_settings() is get_settings()


def test_empty_environment_names_every_required_variable() -> None:
    message = config_error_message()
    for variable in ("LLM_PROVIDER", "PRIMARY_MODEL"):
        assert f"{variable} is missing" in message
    assert ".env.example" in message


@pytest.mark.parametrize("variable", ["LLM_PROVIDER", "PRIMARY_MODEL"])
def test_each_missing_variable_is_named(valid_env: dict[str, str], variable: str) -> None:
    del os.environ[variable]
    assert f"{variable} is missing" in config_error_message()


def test_blank_value_counts_as_missing(valid_env: dict[str, str]) -> None:
    """Copying .env.example leaves 'KEY=' lines; those must read as missing."""
    os.environ["PRIMARY_MODEL"] = ""
    assert "PRIMARY_MODEL is missing" in config_error_message()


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
    del os.environ["PRIMARY_MODEL"]
    del os.environ["ANTHROPIC_API_KEY"]
    message = config_error_message()
    assert "PRIMARY_MODEL is missing" in message
    assert "ANTHROPIC_API_KEY is missing" in message


def test_keys_for_unused_providers_are_optional(valid_env: dict[str, str]) -> None:
    assert get_settings().google_api_key is None


def test_unknown_provider_is_rejected_with_allowed_values(valid_env: dict[str, str]) -> None:
    os.environ["LLM_PROVIDER"] = "mistral"
    message = config_error_message()
    assert "LLM_PROVIDER:" in message
    assert "'anthropic', 'openai' or 'google'" in message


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
    assert get_settings().primary_model == "from-dotenv"


def test_environment_variable_overrides_dotenv(tmp_path: Path) -> None:
    lines = [f"{name}={value}" for name, value in _minimal_env().items()]
    (tmp_path / ".env").write_text("\n".join(lines) + "\n")
    os.environ["PRIMARY_MODEL"] = "from-environment"
    assert get_settings().primary_model == "from-environment"


def _minimal_env() -> dict[str, str]:
    return {
        "ADZUNA_APP_ID": "id",
        "ADZUNA_APP_KEY": "key",
        "LLM_PROVIDER": "google",
        "PRIMARY_MODEL": "from-dotenv",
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
    assert "anthropic:primary-model" in out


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
]


@pytest.mark.parametrize(("provider", "key_var", "cls", "key_attr"), PROVIDER_CASES)
def test_get_llm_builds_the_configured_provider(
    valid_env: dict[str, str], provider: str, key_var: str, cls: type[Any], key_attr: str
) -> None:
    os.environ |= {"LLM_PROVIDER": provider, "PRIMARY_MODEL": "m-1", key_var: "secret-1"}
    llm = get_llm("primary")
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
    ],
)
def test_get_llm_sets_request_timeout(
    valid_env: dict[str, str], cls: type[Any], timeout_attr: str
) -> None:
    provider, key_var = next((p, k) for p, k, c, _ in PROVIDER_CASES if c is cls)
    os.environ |= {"LLM_PROVIDER": provider, key_var: "secret"}
    assert getattr(get_llm("primary"), timeout_attr) == LLM_TIMEOUT_S


def test_get_llm_builds_fallback(valid_env: dict[str, str]) -> None:
    llm = get_llm("fallback")
    assert isinstance(llm, ChatOpenAI)
    assert llm.model_name == "fallback-model"


def test_get_llm_fallback_without_configuration_is_a_config_error(
    valid_env: dict[str, str],
) -> None:
    del os.environ["FALLBACK_PROVIDER"], os.environ["FALLBACK_MODEL"]
    with pytest.raises(ConfigError) as info:
        get_llm("fallback")
    assert "set FALLBACK_PROVIDER and FALLBACK_MODEL" in str(info.value)
    assert ".env.example" in str(info.value)


def test_get_llm_is_cached_per_role(valid_env: dict[str, str]) -> None:
    assert get_llm("primary") is get_llm("primary")
    assert get_llm("primary") is not get_llm("fallback")


# ---------------------------------------------------------------------------
# structured_call
# ---------------------------------------------------------------------------

PROMPT = [SystemMessage(content="Assess the request."), HumanMessage(content="Data Analyst")]
VALID = {"is_clear": True, "parsed": {"raw_text": "Data Analyst, Bangalore"}}
PRIMARY = "anthropic:primary-model"
FALLBACK = "openai:fallback-model"

INVALID_REPLIES = {
    "validator rejects": {"is_clear": False, "questions": [], "parsed": {"raw_text": "x"}},
    "required field missing": {"is_clear": True},
    "wrong type": {"is_clear": "maybe", "parsed": {"raw_text": "x"}},
    "plain text, no tool call": "Sure! The request looks clear to me.",
}


def test_first_valid_reply_is_returned_with_primary_label(install_models: InstallModels) -> None:
    primary, fallback = install_models([VALID])
    result, model = structured_call(ClarityAssessment, PROMPT)
    assert isinstance(result, ClarityAssessment)
    assert result.is_clear is True
    assert model == PRIMARY
    assert (len(primary.prompts), len(fallback.prompts)) == (1, 0)


@pytest.mark.parametrize("bad_reply", INVALID_REPLIES.values(), ids=INVALID_REPLIES.keys())
def test_invalid_output_is_retried_on_primary_with_the_error(
    install_models: InstallModels, bad_reply: Any
) -> None:
    primary, fallback = install_models([bad_reply, VALID])
    result, model = structured_call(ClarityAssessment, PROMPT)
    assert (result.is_clear, model) == (True, PRIMARY)
    assert len(fallback.prompts) == 0
    first, retry = primary.prompts
    assert first == PROMPT
    assert retry[:-1] == PROMPT
    assert isinstance(retry[-1], HumanMessage)
    assert "ClarityAssessment" in str(retry[-1].content)


def test_retry_message_carries_the_validator_error(install_models: InstallModels) -> None:
    primary, _ = install_models([INVALID_REPLIES["validator rejects"], VALID])
    structured_call(ClarityAssessment, PROMPT)
    assert "at least one question" in str(primary.prompts[1][-1].content)


def test_two_invalid_replies_fall_back_with_the_original_prompt(
    install_models: InstallModels,
) -> None:
    bad = INVALID_REPLIES["required field missing"]
    primary, fallback = install_models([bad, bad], [VALID])
    result, model = structured_call(ClarityAssessment, PROMPT)
    assert (result.is_clear, model) == (True, FALLBACK)
    assert len(primary.prompts) == 2
    assert fallback.prompts == [PROMPT]


@pytest.mark.parametrize(
    "api_error",
    [
        TimeoutError("Request timed out after 60s"),
        ConnectionError("Connection refused"),
        RuntimeError("Error code: 429 - rate_limit_error"),
        RuntimeError("Error code: 529 - overloaded_error"),
    ],
    ids=["timeout", "connection", "rate-limit", "overloaded"],
)
def test_api_error_skips_the_retry_and_uses_the_fallback(
    install_models: InstallModels, api_error: Exception
) -> None:
    """The SDK already retried transport errors; asking the same model again would not help."""
    primary, _ = install_models([api_error], [VALID])
    _, model = structured_call(ClarityAssessment, PROMPT)
    assert model == FALLBACK
    assert len(primary.prompts) == 1


def test_all_three_attempts_failing_raises_with_every_failure(
    install_models: InstallModels,
) -> None:
    bad = INVALID_REPLIES["plain text, no tool call"]
    last = TimeoutError("fallback timed out")
    install_models([bad, bad], [last])
    with pytest.raises(StructuredCallError) as info:
        structured_call(ClarityAssessment, PROMPT)
    error = info.value
    assert len(error.failures) == 3
    assert [f.split(":")[0] for f in error.failures] == ["anthropic", "anthropic", "openai"]
    assert "No valid ClarityAssessment after 3 attempt(s)" in str(error)
    assert error.__cause__ is last


def test_without_fallback_two_invalid_replies_raise(
    install_models: InstallModels,
) -> None:
    del os.environ["FALLBACK_PROVIDER"], os.environ["FALLBACK_MODEL"]
    bad = INVALID_REPLIES["wrong type"]
    primary, _ = install_models([bad, bad])
    with pytest.raises(StructuredCallError) as info:
        structured_call(ClarityAssessment, PROMPT)
    assert len(info.value.failures) == 2
    assert len(primary.prompts) == 2


def test_without_fallback_an_api_error_raises_after_one_attempt(
    install_models: InstallModels,
) -> None:
    del os.environ["FALLBACK_PROVIDER"], os.environ["FALLBACK_MODEL"]
    install_models([ConnectionError("down")])
    with pytest.raises(StructuredCallError) as info:
        structured_call(ClarityAssessment, PROMPT)
    assert info.value.failures == ["anthropic:primary-model: ConnectionError: down"]


def test_each_failed_attempt_is_logged_as_a_warning(
    install_models: InstallModels, caplog: pytest.LogCaptureFixture
) -> None:
    install_models([INVALID_REPLIES["wrong type"], TimeoutError("slow")], [VALID])
    with caplog.at_level(logging.WARNING, logger="scout.config"):
        structured_call(ClarityAssessment, PROMPT)
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 2
    assert all("ClarityAssessment" in w for w in warnings)
    assert "TimeoutError: slow" in warnings[1]


def test_long_failure_text_is_summarised(install_models: InstallModels) -> None:
    install_models([RuntimeError("x" * 5_000)], [RuntimeError("down")])
    with pytest.raises(StructuredCallError) as info:
        structured_call(ClarityAssessment, PROMPT)
    assert len(info.value.failures[0]) < 400


def test_structured_call_with_real_provider_model_and_no_key_never_crashes_the_import(
    valid_env: dict[str, str],
) -> None:
    """Config problems surface as ConfigError, which nodes can report, not as AttributeError."""
    del os.environ["ANTHROPIC_API_KEY"]
    with pytest.raises(ConfigError, match="ANTHROPIC_API_KEY is missing"):
        structured_call(ClarityAssessment, PROMPT)
