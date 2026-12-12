"""Settings, chat-model factory and the retry-then-fallback structured LLM call.

Why: one place reads the environment and fails with a readable message (never a stack trace)
when something is missing, and one place decides which model answers and what happens when
it fails, so every node gets identical, tested failure behaviour.

Check a setup from a terminal with ``uv run python -m scout.config``.
"""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal, TypeVar, cast

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from pydantic import (
    BaseModel,
    Field,
    SecretStr,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic_core import ErrorDetails
from pydantic_settings import BaseSettings, SettingsConfigDict

from scout.prompts.repair import build_repair_message

logger = logging.getLogger(__name__)

Provider = Literal["anthropic", "openai", "google"]
Role = Literal["primary", "fallback"]
AdzunaMode = Literal["live", "replay"]
SchemaT = TypeVar("SchemaT", bound=BaseModel)

LLM_TIMEOUT_S = 60.0
"""Per-request timeout. A 50-posting extraction batch can take ~30s; 60s leaves headroom
without letting a hung connection stall the run."""

LLM_SDK_MAX_RETRIES = 2
"""Transport retries inside the provider SDK (429, 5xx, dropped connections, with backoff).
structured_call adds the validation retry and the fallback model on top of these."""

_KEY_FIELD_PROVIDER: dict[str, Provider] = {
    "anthropic_api_key": "anthropic",
    "openai_api_key": "openai",
    "google_api_key": "google",
}

_FAILURE_TEXT_CHARS = 300
"""Each failure is summarised to this length in logs and errors; full detail stays chained."""


class ConfigError(Exception):
    """Settings are missing or invalid. The message is written for the user, shown as-is.

    Carries the individual problems so callers that load several settings classes can
    merge them into one message.
    """

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        lines = "\n".join(f"  - {problem}" for problem in problems)
        super().__init__(f"Configuration problem. Fix these in .env (see .env.example):\n{lines}")

    @classmethod
    def from_validation(cls, exc: ValidationError) -> ConfigError:
        return cls([_describe_error(error) for error in exc.errors()])


class InvalidOutputError(Exception):
    """The model replied, but not with output that validates against the requested schema."""


class StructuredCallError(Exception):
    """Every attempt failed. Nodes catch this and record a warning instead of crashing."""

    def __init__(self, schema_name: str, failures: list[str]) -> None:
        self.failures = failures
        attempts = "; ".join(failures)
        super().__init__(f"No valid {schema_name} after {len(failures)} attempt(s): {attempts}")


@dataclass(frozen=True)
class ModelSpec:
    """A provider plus model name; ``label`` is what run notes record in models_used."""

    provider: Provider
    model: str

    @property
    def label(self) -> str:
        """e.g. ``anthropic:claude-sonnet-5-5``."""
        return f"{self.provider}:{self.model}"


_ENV_CONFIG = SettingsConfigDict(
    env_file=".env",
    env_file_encoding="utf-8",
    # "KEY=" (as copied from .env.example) means unset, so it reads as missing.
    env_ignore_empty=True,
    # Each settings class reads only its own variables; the rest of .env is not an error.
    extra="ignore",
)


class Settings(BaseSettings):
    """LLM settings, read from the environment or a ``.env`` file in the working directory.

    Field order matters: providers are declared before API keys so the key validator can see
    which providers are in use and report every missing key in the same error message.
    """

    model_config = _ENV_CONFIG

    llm_provider: Provider = Field(description="Provider of the primary model.")
    primary_model: str = Field(min_length=1, description="Model used for every LLM call.")
    fallback_provider: Provider | None = Field(None, description="Provider of the fallback.")
    fallback_model: str | None = Field(None, description="Used when the primary fails.")

    anthropic_api_key: SecretStr | None = Field(None, validate_default=True)
    openai_api_key: SecretStr | None = Field(None, validate_default=True)
    google_api_key: SecretStr | None = Field(None, validate_default=True)

    langsmith_tracing: bool = Field(False, description="Send traces to LangSmith.")
    langsmith_api_key: SecretStr | None = Field(None, validate_default=True)

    @field_validator(*_KEY_FIELD_PROVIDER)
    @classmethod
    def _key_present_for_used_provider(
        cls, value: SecretStr | None, info: ValidationInfo
    ) -> SecretStr | None:
        """A provider's key is required only if that provider is primary or fallback."""
        provider = _KEY_FIELD_PROVIDER[str(info.field_name)]
        for setting in ("llm_provider", "fallback_provider"):
            if value is None and info.data.get(setting) == provider:
                variable = str(info.field_name).upper()
                raise ValueError(
                    f"{variable} is missing (required because {setting.upper()}={provider})"
                )
        return value

    @field_validator("langsmith_api_key")
    @classmethod
    def _langsmith_key_when_tracing(
        cls, value: SecretStr | None, info: ValidationInfo
    ) -> SecretStr | None:
        """Tracing without a key would log an upload error on every LLM call."""
        if value is None and info.data.get("langsmith_tracing"):
            raise ValueError(
                "LANGSMITH_API_KEY is missing (required because LANGSMITH_TRACING=true)"
            )
        return value

    @model_validator(mode="after")
    def _fallback_is_complete(self) -> Settings:
        """Half a fallback is a typo, not a choice; fail loudly instead of silently ignoring it."""
        if (self.fallback_provider is None) != (self.fallback_model is None):
            raise ValueError(
                "FALLBACK_PROVIDER and FALLBACK_MODEL must be set together, or both left blank"
            )
        return self

    @property
    def primary(self) -> ModelSpec:
        """The model every call tries first."""
        return ModelSpec(self.llm_provider, self.primary_model)

    @property
    def fallback(self) -> ModelSpec | None:
        """The model tried last, or None when no fallback is configured."""
        if self.fallback_provider is None or self.fallback_model is None:
            return None
        return ModelSpec(self.fallback_provider, self.fallback_model)

    def api_key_for(self, provider: Provider) -> SecretStr:
        """The key for a provider in use. Validators guarantee it is present."""
        key: SecretStr | None = getattr(self, f"{provider}_api_key")
        if key is None:
            raise ConfigError([f"{provider.upper()}_API_KEY is missing"])
        return key


class AdzunaSettings(BaseSettings):
    """Adzuna access and the guards around its small free quota.

    Separate from Settings so replay runs need no Adzuna keys and the budget command needs no
    LLM keys. adzuna_mode is declared before the keys so their validator can see it.
    """

    model_config = _ENV_CONFIG

    adzuna_mode: AdzunaMode = Field(
        "replay",
        description="replay serves recorded fixtures only and never touches the network; "
        "live may call the API. Live must be chosen explicitly so no run spends quota by accident.",
    )
    adzuna_app_id: SecretStr | None = Field(None, validate_default=True)
    adzuna_app_key: SecretStr | None = Field(None, validate_default=True)
    adzuna_call_budget: int = Field(
        25, ge=0, description="Lifetime live calls allowed: the free key's total quota."
    )
    adzuna_max_calls_per_run: int = Field(
        6, ge=0, description="3 title variants x 2 pages; stops one run draining the budget."
    )
    adzuna_cache_ttl_hours: float = Field(
        168, ge=0, description="7 days: market data moves slowly and the quota is tiny."
    )

    @field_validator("adzuna_app_id", "adzuna_app_key")
    @classmethod
    def _keys_required_in_live_mode(
        cls, value: SecretStr | None, info: ValidationInfo
    ) -> SecretStr | None:
        """Replay never calls the API, so keys are only needed in live mode."""
        if value is None and info.data.get("adzuna_mode") == "live":
            variable = str(info.field_name).upper()
            raise ValueError(f"{variable} is missing (required because ADZUNA_MODE=live)")
        return value

    @property
    def secrets(self) -> list[str]:
        """Key values to scrub from anything written to disk."""
        keys = (self.adzuna_app_id, self.adzuna_app_key)
        return [key.get_secret_value() for key in keys if key is not None]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def _describe_error(error: ErrorDetails) -> str:
    """One readable line per problem, named by environment variable, never echoing values."""
    variable = str(error["loc"][0]).upper() if error["loc"] else ""
    if error["type"] == "missing":
        return f"{variable} is missing"
    if error["type"] == "value_error":
        return str(error.get("ctx", {}).get("error", error["msg"]))
    return f"{variable}: {error['msg']}" if variable else error["msg"]


def _export_tracing_env(settings: Settings) -> None:
    """LangSmith reads only os.environ, not our .env parse, so export its two settings."""
    if settings.langsmith_tracing and settings.langsmith_api_key is not None:
        os.environ.setdefault("LANGSMITH_TRACING", "true")
        os.environ.setdefault("LANGSMITH_API_KEY", settings.langsmith_api_key.get_secret_value())


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load and validate settings once per process.

    Raises ConfigError with a readable message; the pydantic traceback is suppressed
    because a config problem is a user error, not a bug.
    """
    try:
        settings = Settings()
    except ValidationError as exc:
        raise ConfigError.from_validation(exc) from None
    _export_tracing_env(settings)
    return settings


@lru_cache(maxsize=1)
def get_adzuna_settings() -> AdzunaSettings:
    """Load and validate Adzuna settings once per process. Raises ConfigError."""
    try:
        return AdzunaSettings()
    except ValidationError as exc:
        raise ConfigError.from_validation(exc) from None


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------
def _chat_model_class(provider: Provider) -> type[BaseChatModel]:
    """Import lazily: each provider SDK is heavy and a run needs at most two of them."""
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI


@lru_cache(maxsize=2)
def get_llm(role: Role = "primary") -> BaseChatModel:
    """Return the chat model for a role, built from settings and cached per process.

    Temperature is left at the provider default: some current models reject any other value,
    and reproducibility comes from structured output plus Python-computed numbers instead.
    """
    settings = get_settings()
    spec = settings.primary if role == "primary" else settings.fallback
    if spec is None:
        raise ConfigError(
            ["No fallback model configured: set FALLBACK_PROVIDER and FALLBACK_MODEL"]
        )
    kwargs: dict[str, Any] = {
        "model": spec.model,
        "api_key": settings.api_key_for(spec.provider),
        "timeout": LLM_TIMEOUT_S,
        "max_retries": LLM_SDK_MAX_RETRIES,
    }
    return _chat_model_class(spec.provider)(**kwargs)


# ---------------------------------------------------------------------------
# Structured call: primary -> primary with the validation error -> fallback
# ---------------------------------------------------------------------------
def _invoke_structured(
    llm: BaseChatModel, schema: type[SchemaT], messages: list[BaseMessage]
) -> SchemaT:
    """One structured-output call. Raises InvalidOutputError if the reply does not validate."""
    runnable = llm.with_structured_output(schema, include_raw=True)
    output = cast(dict[str, Any], runnable.invoke(messages))
    parsing_error = output["parsing_error"]
    if parsing_error is not None:
        raise InvalidOutputError(str(parsing_error)) from parsing_error
    parsed = output["parsed"]
    if not isinstance(parsed, schema):
        raise InvalidOutputError(f"The reply did not call the {schema.__name__} tool.")
    return parsed


def _summarise(exc: Exception) -> str:
    """One line, bounded length: readable in logs and run notes, full detail stays chained."""
    text = " ".join(str(exc).split()) or "(no message)"
    if len(text) > _FAILURE_TEXT_CHARS:
        text = text[:_FAILURE_TEXT_CHARS] + "..."
    return f"{type(exc).__name__}: {text}"


def _attempt(
    role: Role,
    label: str,
    schema: type[SchemaT],
    messages: list[BaseMessage],
    failures: list[str],
) -> tuple[SchemaT | None, Exception | None]:
    """Run one attempt; a failure of any kind is logged and recorded, never raised."""
    try:
        return _invoke_structured(get_llm(role), schema, messages), None
    # Provider SDKs raise unrelated exception types for timeouts, rate limits and outages;
    # every one of them must become a recorded failure so the next attempt can run.
    except Exception as exc:
        failures.append(f"{label}: {_summarise(exc)}")
        logger.warning("%s call for %s failed: %s", label, schema.__name__, _summarise(exc))
        return None, exc


def structured_call(
    model_cls: type[SchemaT], messages: Sequence[BaseMessage]
) -> tuple[SchemaT, str]:
    """Return a validated ``model_cls`` instance and the label of the model that produced it.

    Attempts, in order:
      1. the primary model;
      2. the primary again with the validation error appended, only if attempt 1 replied
         with invalid output (feeding the error back lets the model correct itself; an API
         failure was already retried by the SDK, so repeating it would not help);
      3. the fallback model with the original messages, if one is configured.

    Raises StructuredCallError only when every attempt has failed.
    """
    settings = get_settings()
    prompt = list(messages)
    failures: list[str] = []

    result, error = _attempt("primary", settings.primary.label, model_cls, prompt, failures)
    if result is None and isinstance(error, InvalidOutputError):
        repair = build_repair_message(model_cls.__name__, str(error))
        retry_prompt = [*prompt, repair]
        result, error = _attempt(
            "primary", settings.primary.label, model_cls, retry_prompt, failures
        )
    if result is not None:
        return result, settings.primary.label

    fallback = settings.fallback
    if fallback is not None:
        result, error = _attempt("fallback", fallback.label, model_cls, prompt, failures)
        if result is not None:
            return result, fallback.label
    raise StructuredCallError(model_cls.__name__, failures) from error


# ---------------------------------------------------------------------------
# Setup check (command-line entry point, so printing is intended here)
# ---------------------------------------------------------------------------
def main() -> int:
    """Validate every setting and print the result. Exit code 2 means a config problem."""
    problems: list[str] = []
    for load in (get_settings, get_adzuna_settings):
        try:
            load()
        except ConfigError as exc:
            problems.extend(exc.problems)
    if problems:
        print(ConfigError(problems), file=sys.stderr)
        return 2
    settings, adzuna = get_settings(), get_adzuna_settings()
    fallback = settings.fallback.label if settings.fallback else "none"
    print(
        f"Configuration OK. Primary model: {settings.primary.label}. Fallback: {fallback}. "
        f"Adzuna mode: {adzuna.adzuna_mode}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
