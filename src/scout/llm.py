"""How LLM calls are made: repair retry, fallback, pacing, concurrency and token-aware batching.

Why: every node needs the same failure behaviour, and the free tiers need the same throttling
(Gemini Flash ~10 requests/minute, Groq ~8K tokens/minute), so both live here and nowhere else.
Nodes call ``structured_call`` for single requests and ``batched_structured_call`` for posting
batches, and never touch a chat model directly.
"""

from __future__ import annotations

import json
import logging
import math
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Generic, TypeVar, cast

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.tools import BaseTool
from pydantic import BaseModel

from scout.config import ModelSpec, Purpose, Role, get_llm, get_settings
from scout.prompts.repair import build_repair_message

logger = logging.getLogger(__name__)

SchemaT = TypeVar("SchemaT", bound=BaseModel)
ItemT = TypeVar("ItemT")

_FAILURE_TEXT_CHARS = 300
"""Each failure is summarised to this length in logs and errors; full detail stays chained."""

CHARS_PER_TOKEN = 4.0
"""Calibrated on a live 3-posting extraction: ~4.9 chars per token on Groq gpt-oss (673 tokens
counted). 4.0 overestimates by ~20%, a safety margin that keeps fallback requests under the
per-minute token limit without a tokenizer dependency."""

MESSAGE_OVERHEAD_TOKENS = 8
"""Role markers and separators each chat message adds on top of its text."""


class InvalidOutputError(Exception):
    """The model replied, but not with output that validates against the requested schema."""


class StructuredCallError(Exception):
    """Every attempt failed. Nodes catch this and record a warning instead of crashing."""

    def __init__(self, schema_name: str, failures: list[str]) -> None:
        self.failures = failures
        attempts = "; ".join(failures)
        super().__init__(f"No valid {schema_name} after {len(failures)} attempt(s): {attempts}")


# ---------------------------------------------------------------------------
# Pacing and concurrency
# ---------------------------------------------------------------------------
class CallPacer:
    """Caps in-flight requests (semaphore) and spaces request starts per model.

    Per model, because each provider meters its own requests per minute. The next start time
    is reserved under a lock before sleeping, so parallel batches queue in order instead of
    all waking at once.
    """

    def __init__(
        self,
        min_interval_s: float,
        max_concurrent: int,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.min_interval_s = min_interval_s
        self._semaphore = threading.BoundedSemaphore(max_concurrent)
        self._lock = threading.Lock()
        self._next_start: dict[str, float] = {}
        self._clock = clock
        self._sleep = sleep

    @contextmanager
    def slot(self, model: str) -> Iterator[None]:
        with self._semaphore:
            self._wait_turn(model)
            yield

    def _wait_turn(self, model: str) -> None:
        with self._lock:
            now = self._clock()
            start = max(now, self._next_start.get(model, now))
            self._next_start[model] = start + self.min_interval_s
        if start > now:
            logger.debug("Pacing %s: waiting %.1fs", model, start - now)
            self._sleep(start - now)


@lru_cache(maxsize=1)
def get_pacer() -> CallPacer:
    """One pacer per process, so every node and parallel batch shares the same limits."""
    settings = get_settings()
    return CallPacer(settings.llm_min_seconds_between_calls, settings.llm_max_concurrent_calls)


# ---------------------------------------------------------------------------
# Token estimates and batch splitting
# ---------------------------------------------------------------------------
def estimate_tokens(messages: Sequence[BaseMessage], schema: type[BaseModel]) -> int:
    """Estimated prompt tokens, including the output schema sent as a tool definition."""
    chars = sum(len(str(message.content)) for message in messages)
    chars += len(json.dumps(schema.model_json_schema()))
    return math.ceil(chars / CHARS_PER_TOKEN) + MESSAGE_OVERHEAD_TOKENS * len(messages)


def split_to_fit(
    items: Sequence[ItemT],
    build_messages: Callable[[Sequence[ItemT]], list[BaseMessage]],
    schema: type[BaseModel],
    max_tokens: int,
) -> list[list[ItemT]]:
    """Greedy, order-preserving chunks whose built request fits max_tokens.

    An item too large to fit on its own still gets a chunk of one: the provider decides,
    and the caller reports the failure if it is refused.
    """
    chunks: list[list[ItemT]] = []
    current: list[ItemT] = []
    for item in items:
        candidate = [*current, item]
        if current and estimate_tokens(build_messages(candidate), schema) > max_tokens:
            chunks.append(current)
            candidate = [item]
        current = candidate
    if current:
        chunks.append(current)
    return chunks


# ---------------------------------------------------------------------------
# Attempts
# ---------------------------------------------------------------------------
@dataclass
class _Attempts:
    """Failures so far (for warnings and errors) and the last exception (for chaining)."""

    failures: list[str] = field(default_factory=list)
    last_error: Exception | None = None


JSON_SCHEMA_LLM_TYPES = frozenset({"groq-chat"})
"""Providers asked for JSON-schema output instead of a tool call. Groq's gpt-oss-120b invents
tool names (it called 'write_brief' while only 'BriefDraft' was bound, and Groq rejects that
with a 400); a response_format schema has no tool name to get wrong."""

Check = Callable[[Any], list[str]]
"""Rules a schema cannot express (they need run data, e.g. 'every figure is on the fact
sheet'): returns the problems found, empty if the output is acceptable."""


def _invoke_structured(
    llm: BaseChatModel, schema: type[SchemaT], messages: list[BaseMessage], check: Check | None
) -> SchemaT:
    """One structured-output call. Raises InvalidOutputError if the reply does not validate
    against the schema or breaks a rule of ``check``."""
    if llm._llm_type in JSON_SCHEMA_LLM_TYPES:
        runnable = llm.with_structured_output(schema, method="json_schema", include_raw=True)
    else:
        runnable = llm.with_structured_output(schema, include_raw=True)
    output = cast(dict[str, Any], runnable.invoke(messages))
    parsing_error = output["parsing_error"]
    if parsing_error is not None:
        raise InvalidOutputError(str(parsing_error)) from parsing_error
    parsed = output["parsed"]
    if not isinstance(parsed, schema):
        raise InvalidOutputError(f"The reply was not a {schema.__name__}.")
    problems = check(parsed) if check is not None else []
    if problems:
        raise InvalidOutputError("\n".join(f"- {problem}" for problem in problems))
    return parsed


def _summarise(exc: Exception) -> str:
    """One line, bounded length: readable in logs and run notes, full detail stays chained."""
    text = " ".join(str(exc).split()) or "(no message)"
    if len(text) > _FAILURE_TEXT_CHARS:
        text = text[:_FAILURE_TEXT_CHARS] + "..."
    return f"{type(exc).__name__}: {text}"


def _attempt(
    purpose: Purpose,
    role: Role,
    label: str,
    schema: type[SchemaT],
    messages: list[BaseMessage],
    attempts: _Attempts,
    check: Check | None = None,
) -> SchemaT | None:
    """Run one paced attempt; a failure of any kind is logged and recorded, never raised."""
    try:
        with get_pacer().slot(label):
            return _invoke_structured(get_llm(purpose, role), schema, messages, check)
    # Provider SDKs raise unrelated exception types for timeouts, rate limits and outages;
    # every one of them must become a recorded failure so the next attempt can run.
    except Exception as exc:
        attempts.failures.append(f"{label}: {_summarise(exc)}")
        attempts.last_error = exc
        logger.warning("%s call for %s failed: %s", label, schema.__name__, _summarise(exc))
        return None


def _with_repair(
    purpose: Purpose,
    role: Role,
    label: str,
    schema: type[SchemaT],
    messages: list[BaseMessage],
    attempts: _Attempts,
    check: Check | None = None,
) -> SchemaT | None:
    """One model once; if it replied with invalid output, once more with the error appended.

    Only invalid output earns the retry: feeding the error back lets the model correct itself,
    while an API failure was already retried by the SDK and repeating it would not help.
    """
    result = _attempt(purpose, role, label, schema, messages, attempts, check)
    if result is None and isinstance(attempts.last_error, InvalidOutputError):
        repair = build_repair_message(schema.__name__, str(attempts.last_error))
        result = _attempt(purpose, role, label, schema, [*messages, repair], attempts, check)
    return result


# ---------------------------------------------------------------------------
# Public calls
# ---------------------------------------------------------------------------
def structured_call(
    model_cls: type[SchemaT],
    messages: Sequence[BaseMessage],
    *,
    purpose: Purpose,
    check: Check | None = None,
) -> tuple[SchemaT, str]:
    """Return a validated ``model_cls`` instance and the label of the model that produced it.

    Attempts: the primary, then the fallback (if configured) with the original messages; each
    gets one repair retry with the validation error when its reply is invalid output. ``check``
    adds run-specific rules that count as invalid output, so a broken rule earns the same retry
    with its error text. Raises StructuredCallError only when every attempt has failed.
    """
    settings = get_settings()
    prompt = list(messages)
    attempts = _Attempts()
    models: list[tuple[Role, str]] = [("primary", settings.primary_for(purpose).label)]
    if settings.fallback is not None:
        models.append(("fallback", settings.fallback.label))
    for role, label in models:
        result = _with_repair(purpose, role, label, model_cls, prompt, attempts, check)
        if result is not None:
            return result, label
    raise StructuredCallError(model_cls.__name__, attempts.failures) from attempts.last_error


@dataclass
class BatchOutcome(Generic[SchemaT]):
    """Results of one logical batch, which the fallback may have served in several requests."""

    results: list[SchemaT]
    models_used: list[str]
    failures: list[str]
    failed_items: int
    """Items whose request failed; the caller reports them as not analysed."""


def batched_structured_call(
    schema: type[SchemaT],
    items: Sequence[ItemT],
    build_messages: Callable[[Sequence[ItemT]], list[BaseMessage]],
    *,
    purpose: Purpose,
) -> BatchOutcome[SchemaT]:
    """Analyse a batch: the primary takes it whole; the fallback takes it in token-sized chunks.

    The fallback's free tier (Groq, ~8K tokens/minute) cannot take 50 postings in one request,
    so its chunks are cut to FALLBACK_MAX_BATCH_TOKENS. A failed chunk loses only its own
    items. Never raises for model failures.
    """
    settings = get_settings()
    attempts = _Attempts()
    primary = settings.primary_for(purpose).label
    whole = _with_repair(purpose, "primary", primary, schema, build_messages(items), attempts)
    if whole is not None:
        return BatchOutcome([whole], [primary], attempts.failures, 0)
    fallback = settings.fallback
    if fallback is None:
        return BatchOutcome([], [], attempts.failures, len(items))

    chunks = split_to_fit(items, build_messages, schema, settings.fallback_max_batch_tokens)
    logger.info("Fallback %s: %d items in %d request(s)", fallback.label, len(items), len(chunks))
    results: list[SchemaT] = []
    failed_items = 0
    for chunk in chunks:
        chunk_messages = build_messages(chunk)
        result = _attempt(purpose, "fallback", fallback.label, schema, chunk_messages, attempts)
        if result is None:
            failed_items += len(chunk)
        else:
            results.append(result)
    return BatchOutcome(results, [fallback.label] * len(results), attempts.failures, failed_items)


def tool_turn(
    messages: Sequence[BaseMessage], tools: Sequence[BaseTool], *, purpose: Purpose
) -> tuple[AIMessage, str]:
    """One model turn with tools bound: the primary, then the fallback if the primary fails.

    Returns the reply (its tool_calls may be empty; the caller decides what that means) and
    the label of the model that answered. Raises StructuredCallError only if every model failed.
    """
    settings = get_settings()
    candidates: list[tuple[Role, ModelSpec]] = [("primary", settings.primary_for(purpose))]
    if settings.fallback is not None:
        candidates.append(("fallback", settings.fallback))
    failures: list[str] = []
    for role, spec in candidates:
        try:
            with get_pacer().slot(spec.label):
                reply = get_llm(purpose, role).bind_tools(list(tools)).invoke(list(messages))
        # As in _attempt: provider SDKs raise unrelated types for timeouts, limits and outages.
        except Exception as exc:
            failures.append(f"{spec.label}: {_summarise(exc)}")
            logger.warning("%s tool turn failed: %s", spec.label, _summarise(exc))
            continue
        if isinstance(reply, AIMessage):
            return reply, spec.label
        failures.append(f"{spec.label}: reply was {type(reply).__name__}, not AIMessage")
    raise StructuredCallError("tool call", failures)
