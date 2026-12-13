"""How LLM calls are made: model chains, repair retry, quota skips, pacing and batching.

Why: every node needs the same failure behaviour, and the free tiers need the same throttling
(Gemini Flash ~10 requests/minute, Groq ~8K tokens/minute), so both live here and nowhere else.
Nodes call ``structured_call`` for single requests and ``batched_structured_call`` for posting
batches, and never touch a chat model directly.
"""

from __future__ import annotations

import json
import logging
import math
import sqlite3
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Generic, TypeVar, cast

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.tools import BaseTool
from langgraph.config import get_config
from pydantic import BaseModel

from scout.config import ModelSpec, Provider, Purpose, get_llm, get_settings
from scout.model_quota import Exhaustion, get_quota_ledger, quota_reset
from scout.prompts.repair import build_repair_message
from scout.trace import emit, timed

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
    """Caps in-flight requests (semaphore) and request starts per model per minute.

    Per model, because each provider meters its own requests per minute. A sliding 60s window
    enforces exactly that limit: a run's handful of calls never waits, and a burst of batches
    queues only once it would exceed the provider's quota. (A fixed gap between every call,
    the earlier design, spent 21s of a 26s replay run sleeping.) Start times are reserved
    under a lock in order, so parallel batches queue in turn instead of waking at once.
    """

    WINDOW_S = 60.0

    def __init__(
        self,
        per_minute: int,
        max_concurrent: int,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.per_minute = per_minute
        self._semaphore = threading.BoundedSemaphore(max_concurrent)
        self._lock = threading.Lock()
        self._starts: dict[str, deque[float]] = {}
        self._clock = clock
        self._sleep = sleep

    @contextmanager
    def slot(self, model: str) -> Iterator[None]:
        with self._semaphore:
            self._wait_turn(model)
            yield

    def _wait_turn(self, model: str) -> None:
        if not self.per_minute:
            return
        with self._lock:
            now = self._clock()
            starts = self._starts.setdefault(model, deque())
            while starts and starts[0] <= now - self.WINDOW_S:
                starts.popleft()
            start = max(now, starts[-1]) if starts else now
            if len(starts) >= self.per_minute:
                start = max(start, starts[-self.per_minute] + self.WINDOW_S)
            starts.append(start)
        if start > now:
            logger.debug("Pacing %s: waiting %.1fs", model, start - now)
            self._sleep(start - now)


@lru_cache(maxsize=1)
def get_pacer() -> CallPacer:
    """One pacer per process, so every node and parallel batch shares the same limits."""
    settings = get_settings()
    return CallPacer(settings.llm_requests_per_minute, settings.llm_max_concurrent_calls)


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
# The model chain and its quota ledger
# ---------------------------------------------------------------------------
TOKEN_LIMITED_PROVIDERS: frozenset[Provider] = frozenset({"groq"})
"""Providers whose free tier meters tokens per minute (Groq ~8K): extraction batches are cut
into requests of at most GROQ_MAX_REQUEST_TOKENS for them."""


@dataclass(frozen=True)
class _Model:
    spec: ModelSpec
    quick: bool
    """A quality model with a successor: it hands over fast (see HANDOVER_TIMEOUT_S)."""

    @property
    def label(self) -> str:
        return self.spec.label


def _run_key() -> str:
    """The graph thread the call belongs to, so a skip is logged once per run."""
    try:
        return str(get_config().get("configurable", {}).get("thread_id", ""))
    except RuntimeError:  # called outside a graph run (scripts, tests)
        return ""


def _blocked(spec: ModelSpec) -> Exhaustion | None:
    """The model's recorded quota exhaustion, if any; a broken ledger never blocks a call."""
    ledger = get_quota_ledger()
    try:
        exhaustion = ledger.blocked(spec.label)
    except (sqlite3.Error, OSError) as exc:
        logger.warning("Model quota ledger unavailable (%s); trying %s anyway.", exc, spec.label)
        return None
    if exhaustion is not None and ledger.first_notice(_run_key(), spec.label):
        emit("model_skip", f"Skipping {spec.label}: quota", model=spec.label)
        logger.warning("Skipping %s: %s", spec.label, exhaustion.describe())
    return exhaustion


def _models(purpose: Purpose, attempts: _Attempts) -> list[_Model]:
    """The chain for this purpose, minus models out of quota (each skip is a failure line)."""
    chain = get_settings().chain(purpose)
    models: list[_Model] = []
    for position, spec in enumerate(chain):
        exhaustion = _blocked(spec)
        if exhaustion is not None:
            attempts.failures.append(f"{spec.label}: skipped, {exhaustion.describe()}")
            continue
        models.append(_Model(spec, quick=purpose == "quality" and position < len(chain) - 1))
    return models


def _note_quota(spec: ModelSpec, exc: Exception) -> None:
    """Record a 429 that says when it ends; anything else (timeouts included) is not recorded."""
    ledger = get_quota_ledger()
    try:
        exhausted = quota_reset(exc, ledger.clock())
        if exhausted is not None:
            ledger.record(spec.label, exhausted.until, exhausted.reason)
            logger.warning("%s: %s; skipping it till then.", spec.label, exhausted.describe())
    except (sqlite3.Error, OSError) as error:
        logger.warning("Could not record %s's quota in the ledger: %s", spec.label, error)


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
    """One line, bounded length: readable in logs and run notes, full detail stays chained.

    Head and tail, not head alone: a parser error echoes the model's whole reply first and
    names the actual problem last, so a cut at the head hid why a real Groq draft failed.
    """
    text = " ".join(str(exc).split()) or "(no message)"
    if len(text) > _FAILURE_TEXT_CHARS:
        half = _FAILURE_TEXT_CHARS // 2
        text = f"{text[:half]} ... {text[-half:]}"
    return f"{type(exc).__name__}: {text}"


def _attempt(
    model: _Model,
    schema: type[SchemaT],
    messages: list[BaseMessage],
    attempts: _Attempts,
    check: Check | None = None,
) -> SchemaT | None:
    """Run one paced attempt; a failure of any kind is logged and recorded, never raised."""
    try:
        with get_pacer().slot(model.label), timed("model", model.label, model=model.label):
            return _invoke_structured(get_llm(model.spec, model.quick), schema, messages, check)
    # Provider SDKs raise unrelated exception types for timeouts, rate limits and outages;
    # every one of them must become a recorded failure so the next attempt can run.
    except Exception as exc:
        attempts.failures.append(f"{model.label}: {_summarise(exc)}")
        emit("model_failure", type(exc).__name__, model=model.label)
        attempts.last_error = exc
        logger.warning("%s call for %s failed: %s", model.label, schema.__name__, _summarise(exc))
        _note_quota(model.spec, exc)
        return None


def _with_repair(
    model: _Model,
    schema: type[SchemaT],
    messages: list[BaseMessage],
    attempts: _Attempts,
    check: Check | None = None,
) -> SchemaT | None:
    """One model once; if it replied with invalid output, once more with the error appended.

    Only invalid output earns the retry: feeding the error back lets the model correct itself,
    while an API failure was already retried by the SDK and repeating it would not help.
    """
    result = _attempt(model, schema, messages, attempts, check)
    if result is None and isinstance(attempts.last_error, InvalidOutputError):
        emit("retry", f"Repairing {schema.__name__}", model=model.label)
        repair = build_repair_message(schema.__name__, str(attempts.last_error))
        result = _attempt(model, schema, [*messages, repair], attempts, check)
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

    Each model of the purpose's chain in turn, skipping those out of quota, with the original
    messages; each gets one repair retry with the validation error when its reply is invalid
    output. ``check`` adds run-specific rules that count as invalid output, so a broken rule
    earns the same retry with its error text. Raises StructuredCallError only when every
    model has failed or been skipped.
    """
    prompt = list(messages)
    attempts = _Attempts()
    for model in _models(purpose, attempts):
        result = _with_repair(model, model_cls, prompt, attempts, check)
        if result is not None:
            return result, model.label
    raise StructuredCallError(model_cls.__name__, attempts.failures) from attempts.last_error


@dataclass
class BatchOutcome(Generic[SchemaT]):
    """Results of one logical batch, which several models and requests may have served."""

    results: list[SchemaT]
    models_used: list[str]
    failures: list[str]
    failed_items: int
    """Items whose request failed; the caller reports them as not analysed."""


def _requests(
    model: _Model,
    items: Sequence[ItemT],
    build_messages: Callable[[Sequence[ItemT]], list[BaseMessage]],
    schema: type[BaseModel],
) -> list[list[ItemT]]:
    """The whole batch in one request, or token-sized chunks for a token-limited provider."""
    if model.spec.provider not in TOKEN_LIMITED_PROVIDERS:
        return [list(items)]
    limit = get_settings().groq_max_request_tokens
    return split_to_fit(items, build_messages, schema, limit)


def batched_structured_call(
    schema: type[SchemaT],
    items: Sequence[ItemT],
    build_messages: Callable[[Sequence[ItemT]], list[BaseMessage]],
    *,
    purpose: Purpose,
) -> BatchOutcome[SchemaT]:
    """Analyse a batch down the chain: items a model fails on pass to the next model.

    A model takes the batch whole, or in token-sized chunks if its provider is token-limited
    (Groq's free tier cannot take 50 postings in one request). A model that runs out of quota
    mid-batch is not asked for its remaining chunks. Never raises for model failures.
    """
    attempts = _Attempts()
    results: list[SchemaT] = []
    labels: list[str] = []
    pending = list(items)
    for model in _models(purpose, attempts):
        if not pending:
            break
        failed: list[ItemT] = []
        for chunk in _requests(model, pending, build_messages, schema):
            out_of_quota = bool(failed) and _blocked(model.spec) is not None
            result = (
                None
                if out_of_quota
                else _with_repair(model, schema, build_messages(chunk), attempts)
            )
            if result is None:
                failed += chunk
            else:
                results.append(result)
                labels.append(model.label)
        pending = failed
    return BatchOutcome(results, labels, attempts.failures, len(pending))


def tool_turn(
    messages: Sequence[BaseMessage], tools: Sequence[BaseTool], *, purpose: Purpose
) -> tuple[AIMessage, str]:
    """One model turn with tools bound, down the chain until a model answers.

    Returns the reply (its tool_calls may be empty; the caller decides what that means) and
    the label of the model that answered. Raises StructuredCallError only if every model
    failed or was skipped.
    """
    attempts = _Attempts()
    for model in _models(purpose, attempts):
        try:
            with get_pacer().slot(model.label), timed("model", model.label, model=model.label):
                llm = get_llm(model.spec, model.quick)
                reply = llm.bind_tools(list(tools)).invoke(list(messages))
        # As in _attempt: provider SDKs raise unrelated types for timeouts, limits and outages.
        except Exception as exc:
            attempts.failures.append(f"{model.label}: {_summarise(exc)}")
            emit("model_failure", type(exc).__name__, model=model.label)
            logger.warning("%s tool turn failed: %s", model.label, _summarise(exc))
            _note_quota(model.spec, exc)
            continue
        if isinstance(reply, AIMessage):
            return reply, model.label
        attempts.failures.append(f"{model.label}: reply was {type(reply).__name__}, not AIMessage")
    raise StructuredCallError("tool call", attempts.failures)
