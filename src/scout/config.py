"""Settings and the chat-model factory.

Why: one place reads the environment and fails with a readable message (never a stack trace)
when something is missing, and one place turns settings into chat models. How calls are made
(retries, fallback, pacing, batching) lives in scout.llm.

Check a setup from a terminal with ``uv run python -m scout.config``.
"""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import Annotated, Any, Literal, get_args

from langchain_core.language_models import BaseChatModel
from pydantic import (
    Field,
    SecretStr,
    ValidationError,
    ValidationInfo,
    field_validator,
)
from pydantic_core import ErrorDetails
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

logger = logging.getLogger(__name__)

Provider = Literal["anthropic", "openai", "google", "groq", "openrouter"]
PROVIDERS: tuple[Provider, ...] = get_args(Provider)
Purpose = Literal["fast", "quality"]
SourceMode = Literal["live", "replay"]
SourceName = Literal["adzuna", "jsearch"]
SOURCE_NAMES: tuple[SourceName, ...] = get_args(SourceName)
SOURCE_LABELS: dict[SourceName, str] = {"adzuna": "Adzuna", "jsearch": "JSearch"}
"""How the brief and the run notes name each source."""

ATTEMPT_TIMEOUT_S: dict[Purpose, float] = {"fast": 30.0, "quality": 45.0}
"""How long one model attempt may take before the next model in the chain takes over.
Measured (Gemini free tier, 13 Dec 2026): Flash-Lite extracts 50 postings in ~10s and writes a
brief in 2-6s, so a model still silent at 3x that has stalled. One limit covers the pacing
wait and the request: a stall costs this long once, never x SDK retries."""

INTAKE_ATTEMPT_TIMEOUT_S = 8.0
"""Intake (the first parse and every clarify answer) is the step a person waits on with
nothing on screen, so a model gets 8s there before the next one takes over. Intake's prompt
and output are small: Flash-Lite answered in 1.2-10s on 4 tricky inputs (13 Dec 2026)."""

NODE_DEADLINE_S = 60.0
"""All of one node's model calls (chain, repair retry, fetch's tool turns) end by then; models
left in the chain are skipped and the node falls back (direct search, template brief)."""

RUN_DEADLINE_S = 80.0
"""Model time from plan approval to the brief. With the per-node deadline alone, three stalled
nodes could take 3 x 60s; this cap keeps the worst replay run under 90s (the rest is
search, metrics and rendering, about a second in replay)."""

EXTRACT_BATCH_SIZE_DEFAULT = 50
"""Measured on Flash-Lite (thinking low): 10s per 50 postings, 6x under a 60s budget, with no
quality loss against batches of 10 or 25. One batch per Adzuna page keeps calls few under pacing."""

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
"""OpenRouter speaks the OpenAI chat API, so ChatOpenAI serves it (no extra dependency)."""

OPENROUTER_MAX_OUTPUT_TOKENS = 16_000
"""Cap on each reply. Why: OpenRouter reserves a request's maximum cost against the balance
while it runs, and DeepSeek V4.1 Flash's default maximum is 393K output tokens, so a few
parallel calls on a small balance were refused with 402. A 50-posting extraction is a few
thousand tokens of JSON; 16K leaves wide headroom."""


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


@dataclass(frozen=True)
class ModelSpec:
    """A provider plus model name; ``label`` is what run notes record in models_used."""

    provider: Provider
    model: str

    @property
    def label(self) -> str:
        """e.g. ``anthropic:claude-sonnet-5-5``."""
        return f"{self.provider}:{self.model}"


def parse_chain(value: object, variable: str) -> object:
    """'google:gemini-3.5-flash-lite,groq:openai/gpt-oss-120b' -> ModelSpecs, in order.

    Split on the first colon only: Groq model names contain a slash and could contain a colon.
    Anything but a string (already parsed) is passed on for pydantic to check.
    """
    if not isinstance(value, str):
        return value
    specs: list[ModelSpec] = []
    for entry in (part.strip() for part in value.split(",") if part.strip()):
        provider, colon, model = (piece.strip() for piece in entry.partition(":"))
        if not colon or not model:
            raise ValueError(
                f"{variable}: '{entry}' must be provider:model, e.g. google:gemini-3.5-flash-lite"
            )
        if provider not in PROVIDERS:
            raise ValueError(
                f"{variable}: unknown provider '{provider}' in '{entry}' "
                "(use anthropic, openai, google, groq or openrouter)"
            )
        specs.append(ModelSpec(provider, model))
    if len(set(specs)) != len(specs):
        raise ValueError(f"{variable}: a model is listed twice")
    return tuple(specs)


ModelChain = Annotated[tuple[ModelSpec, ...], NoDecode]
"""Read from a comma-separated env value by parse_chain, not as JSON."""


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

    Field order matters: API keys are declared before the model chains so each chain's
    validator can see which of its providers have a key. A provider without a key is skipped
    in its chain (an optional fallback such as OpenRouter costs nothing to list); a chain
    with no keyed model at all is a config error naming the keys to set.
    """

    model_config = _ENV_CONFIG

    anthropic_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    google_api_key: SecretStr | None = None
    groq_api_key: SecretStr | None = None
    openrouter_api_key: SecretStr | None = None

    fast_models: ModelChain = Field(
        min_length=1,
        description="Intake, plan, fetch and extraction, tried in order: interactive or "
        "parallel calls, so latency matters. Measured: Flash-Lite 1-10s per intake turn and 10s "
        "per 50-posting batch, same quality as Flash, which took 22-81s.",
    )
    quality_models: ModelChain = Field(
        min_length=1,
        description="write_brief only, tried in order: one client-facing call per run, where "
        "prose quality is worth the latency.",
    )

    llm_requests_per_minute: int = Field(
        10,
        ge=0,
        description="Request starts per model in any 60s window. Free tiers cap requests per "
        "minute (Gemini Flash ~10), so this stays under them without a retry storm, while a "
        "run's few calls never wait. 0 turns pacing off (tests).",
    )
    llm_max_concurrent_calls: int = Field(
        2, ge=1, description="Semaphore on in-flight LLM requests across parallel batches."
    )
    extract_batch_size: int = Field(
        EXTRACT_BATCH_SIZE_DEFAULT,
        ge=1,
        le=50,
        description="Postings per extraction call; batches run in parallel within the semaphore.",
    )
    groq_max_request_tokens: int = Field(
        6000,
        ge=500,
        description="Max estimated prompt tokens per Groq request; larger extraction batches "
        "are split. Groq's free tier allows ~8K tokens/minute including the reply, so 6K "
        "leaves room for the answer.",
    )

    langsmith_tracing: bool = Field(False, description="Send traces to LangSmith.")
    langsmith_api_key: SecretStr | None = Field(None, validate_default=True)

    @field_validator("fast_models", "quality_models", mode="before")
    @classmethod
    def _parse_chain(cls, value: object, info: ValidationInfo) -> object:
        return parse_chain(value, str(info.field_name).upper())

    @field_validator("fast_models", "quality_models")
    @classmethod
    def _some_model_has_a_key(
        cls, chain: tuple[ModelSpec, ...], info: ValidationInfo
    ) -> tuple[ModelSpec, ...]:
        """At least one model of the chain must be callable; keyless ones are skipped."""
        if any(info.data.get(f"{spec.provider}_api_key") for spec in chain):
            return chain
        keys = sorted({f"{spec.provider.upper()}_API_KEY" for spec in chain})
        raise ValueError(
            f"{str(info.field_name).upper()} has no model with an API key: "
            + ", ".join(f"{key} is missing" for key in keys)
        )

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

    def chain(self, purpose: Purpose) -> tuple[ModelSpec, ...]:
        """The models a call for this purpose tries, in order: those with an API key."""
        listed = self.fast_models if purpose == "fast" else self.quality_models
        return tuple(spec for spec in listed if self.has_key(spec.provider))

    def has_key(self, provider: Provider) -> bool:
        return getattr(self, f"{provider}_api_key") is not None

    def keyless(self) -> list[str]:
        """Models listed in a chain but skipped because their provider has no key."""
        listed = dict.fromkeys([*self.fast_models, *self.quality_models])
        return [spec.label for spec in listed if not self.has_key(spec.provider)]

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

    adzuna_mode: SourceMode = Field(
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


def parse_sources(value: object, variable: str = "SOURCES") -> object:
    """'adzuna,jsearch' -> ('adzuna', 'jsearch'); unknown or repeated names are config errors."""
    if not isinstance(value, str):
        return value
    names = [name.strip().lower() for name in value.split(",") if name.strip()]
    unknown = [name for name in names if name not in SOURCE_NAMES]
    if unknown:
        known = ", ".join(SOURCE_NAMES)
        raise ValueError(f"{variable}: unknown source {unknown[0]!r} (use {known})")
    if len(set(names)) != len(names):
        raise ValueError(f"{variable}: a source is listed twice")
    return tuple(names)


class SourceSettings(BaseSettings):
    """Which job sources a run searches. Every enabled source is searched for every query."""

    model_config = _ENV_CONFIG

    sources: Annotated[tuple[SourceName, ...], NoDecode] = Field(
        SOURCE_NAMES, min_length=1, description="Comma-separated, e.g. adzuna,jsearch."
    )

    @field_validator("sources", mode="before")
    @classmethod
    def _parse(cls, value: object) -> object:
        return parse_sources(value)


class JSearchSettings(BaseSettings):
    """JSearch (OpenWeb Ninja) access, under the same guards as Adzuna.

    Only the search endpoint is ever called: the estimated-salary and company-salary
    endpoints are salary products, and the brief must compute pay from postings itself.
    """

    model_config = _ENV_CONFIG

    jsearch_mode: SourceMode = Field(
        "replay", description="replay serves recorded fixtures only; live may call the API."
    )
    jsearch_api_key: SecretStr | None = Field(None, validate_default=True)
    jsearch_call_budget: int = Field(
        150, ge=0, description="Requests per calendar month (UTC); each page is one request."
    )
    jsearch_max_pages_per_run: int = Field(
        5, ge=0, description="5 pages = 50 postings, as many as one Adzuna page."
    )
    jsearch_cache_ttl_hours: float = Field(
        168, ge=0, description="7 days, as for Adzuna: market data moves slowly."
    )
    jsearch_reserved_credits: int = Field(
        60,
        ge=0,
        description="Requests a public live run may never spend (OWNER_MODE=true may): the "
        "owner keeps enough of the month for recordings and a live demo, whatever visitors do.",
    )

    @field_validator("jsearch_api_key")
    @classmethod
    def _key_required_in_live_mode(
        cls, value: SecretStr | None, info: ValidationInfo
    ) -> SecretStr | None:
        if value is None and info.data.get("jsearch_mode") == "live":
            raise ValueError("JSEARCH_API_KEY is missing (required because JSEARCH_MODE=live)")
        return value

    @property
    def secrets(self) -> list[str]:
        return [self.jsearch_api_key.get_secret_value()] if self.jsearch_api_key else []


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


@lru_cache(maxsize=1)
def get_jsearch_settings() -> JSearchSettings:
    """Load and validate JSearch settings once per process. Raises ConfigError."""
    try:
        return JSearchSettings()
    except ValidationError as exc:
        raise ConfigError.from_validation(exc) from None


class UiSettings(BaseSettings):
    """The web UI's switches."""

    model_config = _ENV_CONFIG

    allow_live_mode: bool = Field(
        False,
        description="Off by default: anyone who can open a deployed UI could otherwise spend "
        "the job sources' tiny live budgets (Adzuna: 25 calls in total). On a shared UI, "
        "visitors' live runs are capped by PublicLiveSettings unless OWNER_MODE=true. The "
        "Streamlit app reads it; the web app ignores it and allows live search only in a "
        "browser holding the owner cookie (OWNER_TOKEN, api/owner.py).",
    )
    owner_token: SecretStr | None = Field(
        None,
        min_length=20,
        description="The web app's owner passcode (at least 20 characters): entering it sets a "
        "signed 12-hour cookie that allows live search, without visitor caps, for that browser "
        "only. Unset, nobody can unlock live search on the web app.",
    )
    expose_docs: bool = Field(
        False,
        description="Serve /docs and /openapi.json. Off in production: the schema maps every "
        "route for a visitor and helps no one using the workspace.",
    )
    log_format: Literal["text", "json"] = Field(
        "text",
        description="json in the container: one object per line with the run id, for log "
        "search; text keeps local development readable.",
    )


class PublicLiveSettings(BaseSettings):
    """Caps on live mode for anyone who is not the owner (sources/public.py enforces them).

    Why: with ALLOW_LIVE_MODE=true a deployed link can spend real API calls. Visitors get a
    few capped live runs on JSearch (150 requests a month); Adzuna (25 calls in total) is
    never live for them. OWNER_MODE=true, on the owner's machine, lifts every cap here.
    """

    model_config = _ENV_CONFIG

    owner_mode: bool = Field(
        False, description="True only where the owner runs it: no permits, no reserve."
    )
    public_live_sources: Annotated[tuple[SourceName, ...], NoDecode] = Field(
        ("jsearch",), description="Sources a visitor's run may call live."
    )
    public_live_max_runs_per_day: int = Field(
        5, ge=0, description="Live runs per UTC day across all visitors: 5 x 3 pages = 15 a day."
    )
    public_live_max_pages_per_run: int = Field(
        3, ge=0, description="3 JSearch pages = 30 postings, enough for a Medium-confidence brief."
    )
    public_live_per_ip_per_hour: int = Field(
        1, ge=0, description="One visitor cannot use the whole day's runs in a minute."
    )

    @field_validator("public_live_sources", mode="before")
    @classmethod
    def _parse(cls, value: object) -> object:
        return parse_sources(value, "PUBLIC_LIVE_SOURCES")

    @field_validator("public_live_sources")
    @classmethod
    def _never_adzuna(cls, value: tuple[SourceName, ...]) -> tuple[SourceName, ...]:
        if "adzuna" in value:
            raise ValueError(
                "PUBLIC_LIVE_SOURCES may not include adzuna: its key allows 25 calls in total, "
                "so it is live only with OWNER_MODE=true"
            )
        return value


@lru_cache(maxsize=1)
def get_public_live_settings() -> PublicLiveSettings:
    """Load the public live-mode caps once per process. Raises ConfigError."""
    try:
        return PublicLiveSettings()
    except ValidationError as exc:
        raise ConfigError.from_validation(exc) from None


@lru_cache(maxsize=1)
def get_ui_settings() -> UiSettings:
    """Load the UI settings once per process. Raises ConfigError."""
    try:
        return UiSettings()
    except ValidationError as exc:
        raise ConfigError.from_validation(exc) from None


@lru_cache(maxsize=1)
def get_source_settings() -> SourceSettings:
    """Load the list of enabled sources once per process. Raises ConfigError."""
    try:
        return SourceSettings()
    except ValidationError as exc:
        raise ConfigError.from_validation(exc) from None


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------
def _chat_model_class(provider: Provider) -> type[BaseChatModel]:
    """Import lazily: each provider SDK is heavy and a run needs only the ones it uses."""
    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic
    if provider in ("openai", "openrouter"):
        from langchain_openai import ChatOpenAI

        return ChatOpenAI
    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI
    from langchain_groq import ChatGroq

    return ChatGroq


def _low_reasoning_kwargs(spec: ModelSpec) -> dict[str, Any]:
    """Keep reasoning models on their lowest supported thinking level.

    Field extraction and short prose do not need deep reasoning, and thinking tokens cost
    time and quota. Measured on 3 postings: Gemini 3.8 Flash took 87s and 740 output tokens
    by default, 21s and 181 tokens at "low", same extraction ("minimal" is rejected).
    Groq gpt-oss reasoning tokens count against the ~8K tokens/minute free tier.
    """
    if spec.provider == "google" and spec.model.startswith("gemini-3"):
        return {"thinking_level": "low"}
    if spec.provider == "groq" and "gpt-oss" in spec.model:
        return {"reasoning_effort": "low"}
    return {}


OPENROUTER_REASONING: dict[Purpose, dict[str, Any]] = {
    "fast": {"enabled": False},
    "quality": {"effort": "low"},
}
"""DeepSeek V4.1 Flash on OpenRouter, measured 13 Dec 2026: extraction of 50 Bangalore
postings at effort "low" took 19s, 29s, then stalled past 30s; with reasoning off, 14s and
15s, all 50 back. The brief needs the reasoning: off, it failed the grounding checks 3 of 3
times; at "low" it passed first try 3 of 3."""


def _openrouter_kwargs(purpose: Purpose) -> dict[str, Any]:
    """Route only to hosts that honour every parameter sent; reasoning per purpose.

    Why the routing: OpenRouter serves one model from many hosts and may pick one that
    ignores response_format, which would turn into invalid output.
    """
    return {
        "base_url": OPENROUTER_BASE_URL,
        "max_tokens": OPENROUTER_MAX_OUTPUT_TOKENS,
        "extra_body": {
            "provider": {"require_parameters": True},
            "reasoning": OPENROUTER_REASONING[purpose],
        },
    }


def supports_temperature(spec: ModelSpec) -> bool:
    """Opt in only for configurable families. Flash-Lite 3.5 and Flash 3.8 are fixed."""
    name = spec.model.lower().split("/")[-1]
    return (
        spec.provider in ("groq", "openrouter")
        or (spec.provider == "openai" and name.startswith(("gpt-4", "gpt-3.5")))
        or (spec.provider == "anthropic" and name.startswith(("claude-3", "claude-sonnet-4-5")))
        or (
            spec.provider == "google"
            and name.startswith(("gemini-2.0", "gemini-3.0", "gemini-3.1"))
        )
    )


@lru_cache(maxsize=8)
def get_llm(
    spec: ModelSpec, timeout: float = ATTEMPT_TIMEOUT_S["fast"], purpose: Purpose = "fast"
) -> BaseChatModel:
    """Return the chat model for a spec, built from settings and cached per process.

    ``timeout`` is the purpose's attempt limit, sent to the provider so a stalled request is
    also ended on its side; llm.py enforces it on ours. No SDK retries: retrying a stalled or
    failing provider is the wait the chain exists to avoid, so the next model is the retry.
    Pin sampling only on models that accept it; leave reasoning-only providers that restrict
    sampling parameters at their defaults.
    """
    settings = get_settings()
    kwargs: dict[str, Any] = {
        "model": spec.model,
        "api_key": settings.api_key_for(spec.provider),
        "timeout": timeout,
        "max_retries": 0,
    }
    if supports_temperature(spec):
        kwargs["temperature"] = 0
    kwargs |= _low_reasoning_kwargs(spec)
    if spec.provider == "openrouter":
        kwargs |= _openrouter_kwargs(purpose)
    return _chat_model_class(spec.provider)(**kwargs)


# ---------------------------------------------------------------------------
# Setup check (command-line entry point, so printing is intended here)
# ---------------------------------------------------------------------------
def _mode(source: SourceName) -> SourceMode:
    if source == "adzuna":
        return get_adzuna_settings().adzuna_mode
    return get_jsearch_settings().jsearch_mode


def config_problems() -> list[str]:
    """Every problem in the settings a run needs, at once, so the user fixes .env in one pass:
    the models, SOURCES and each enabled source (a typo should stop the run, not become a
    warning in the brief)."""
    problems: list[str] = []
    loaders: dict[str, Callable[[], object]] = {
        "adzuna": get_adzuna_settings,
        "jsearch": get_jsearch_settings,
    }
    try:
        enabled = get_source_settings().sources
    except ConfigError as exc:
        problems.extend(exc.problems)
        enabled = ()
    checks: list[Callable[[], object]] = [
        get_settings,
        get_public_live_settings,
        *(loaders[name] for name in enabled),
    ]
    for load in checks:
        try:
            load()
        except ConfigError as exc:
            problems.extend(exc.problems)
    return problems


def main() -> int:
    """Validate every setting and print the result. Exit code 2 means a config problem."""
    problems = config_problems()
    if problems:
        print(ConfigError(problems), file=sys.stderr)
        return 2
    settings = get_settings()
    fast, quality = (" > ".join(s.label for s in settings.chain(p)) for p in ("fast", "quality"))
    sources = ", ".join(
        f"{SOURCE_LABELS[name]} ({_mode(name)})" for name in get_source_settings().sources
    )
    print(
        f"Configuration OK. Fast: {fast} (extraction batches of {settings.extract_batch_size}). "
        f"Quality: {quality}. Sources: {sources}."
    )
    if skipped := settings.keyless():
        print(f"Skipped, no API key: {', '.join(skipped)}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
