"""Tests for scout.llm: structured_call, pacing, token-aware batching.

LLMs are ScriptedChatModel fakes (see tests/fakes.py); nothing touches the network.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Sequence
from typing import Any

import httpx
import pytest
import respx
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from pydantic import BaseModel, SecretStr

from scout.config import ConfigError, ModelSpec
from scout.llm import (
    CallPacer,
    InvalidOutputError,
    StructuredCallError,
    _invoke_structured,
    batched_structured_call,
    estimate_tokens,
    split_to_fit,
    structured_call,
)
from scout.schemas import BatchExtraction, ClarityAssessment
from tests.fakes import InstallModels, ScriptedChatModel

# ---------------------------------------------------------------------------
# structured_call
# ---------------------------------------------------------------------------

PROMPT = [SystemMessage(content="Assess the request."), HumanMessage(content="Data Analyst")]
VALID = {"is_clear": True, "parsed": {"raw_text": "Data Analyst, Bangalore"}}
PRIMARY = "anthropic:quality-model"
FAST = "anthropic:fast-model"
FALLBACK = "openai:fallback-model"

INVALID_REPLIES = {
    "validator rejects": {"is_clear": False, "questions": [], "parsed": {"raw_text": "x"}},
    "required field missing": {"is_clear": True},
    "wrong type": {"is_clear": "maybe", "parsed": {"raw_text": "x"}},
    "plain text, no tool call": "Sure! The request looks clear to me.",
}


def test_first_valid_reply_is_returned_with_primary_label(install_models: InstallModels) -> None:
    primary, fallback = install_models([VALID])
    result, model = structured_call(ClarityAssessment, PROMPT, purpose="quality")
    assert isinstance(result, ClarityAssessment)
    assert result.is_clear is True
    assert model == PRIMARY
    assert (len(primary.prompts), len(fallback.prompts)) == (1, 0)


def no_location(result: ClarityAssessment) -> list[str]:
    """A run-specific rule the schema cannot express."""
    return [] if result.parsed.location else ["parsed.location is required for this run."]


VALID_WITH_LOCATION = {"is_clear": True, "parsed": {"raw_text": "x", "location": "Pune"}}


def test_a_broken_check_is_retried_with_its_problems_then_falls_back(
    install_models: InstallModels,
) -> None:
    primary, _ = install_models([VALID, VALID], [VALID_WITH_LOCATION])
    result, model = structured_call(ClarityAssessment, PROMPT, purpose="quality", check=no_location)
    assert (result.parsed.location, model) == ("Pune", FALLBACK)
    retry = str(primary.prompts[1][-1].content)
    assert "- parsed.location is required for this run." in retry


def test_every_model_breaking_the_check_raises(install_models: InstallModels) -> None:
    install_models([VALID, VALID], [VALID])
    with pytest.raises(StructuredCallError, match=r"parsed\.location is required"):
        structured_call(ClarityAssessment, PROMPT, purpose="quality", check=no_location)


@pytest.mark.parametrize("bad_reply", INVALID_REPLIES.values(), ids=INVALID_REPLIES.keys())
def test_invalid_output_is_retried_on_primary_with_the_error(
    install_models: InstallModels, bad_reply: Any
) -> None:
    primary, fallback = install_models([bad_reply, VALID])
    result, model = structured_call(ClarityAssessment, PROMPT, purpose="quality")
    assert (result.is_clear, model) == (True, PRIMARY)
    assert len(fallback.prompts) == 0
    first, retry = primary.prompts
    assert first == PROMPT
    assert retry[:-1] == PROMPT
    assert isinstance(retry[-1], HumanMessage)
    assert "ClarityAssessment" in str(retry[-1].content)


def test_retry_message_carries_the_validator_error(install_models: InstallModels) -> None:
    primary, _ = install_models([INVALID_REPLIES["validator rejects"], VALID])
    structured_call(ClarityAssessment, PROMPT, purpose="quality")
    assert "at least one question" in str(primary.prompts[1][-1].content)


def test_two_invalid_replies_fall_back_with_the_original_prompt(
    install_models: InstallModels,
) -> None:
    bad = INVALID_REPLIES["required field missing"]
    primary, fallback = install_models([bad, bad], [VALID])
    result, model = structured_call(ClarityAssessment, PROMPT, purpose="quality")
    assert (result.is_clear, model) == (True, FALLBACK)
    assert len(primary.prompts) == 2
    assert fallback.prompts == [PROMPT]


def test_invalid_fallback_reply_is_repaired_once_with_its_error(
    install_models: InstallModels,
) -> None:
    """A real run lost the fallback's good brief to one broken rule; one retry fixes it."""
    bad = INVALID_REPLIES["validator rejects"]
    _, fallback = install_models([RuntimeError("Error code: 429")], [bad, VALID])
    result, model = structured_call(ClarityAssessment, PROMPT, purpose="quality")
    assert (result.is_clear, model) == (True, FALLBACK)
    assert fallback.prompts[0] == PROMPT
    assert "at least one question" in str(fallback.prompts[1][-1].content)


def test_four_invalid_replies_raise_with_every_failure(install_models: InstallModels) -> None:
    bad = INVALID_REPLIES["wrong type"]
    install_models([bad, bad], [bad, bad])
    with pytest.raises(StructuredCallError) as info:
        structured_call(ClarityAssessment, PROMPT, purpose="quality")
    labels = [f.split(":")[0] for f in info.value.failures]
    assert labels == ["anthropic", "anthropic", "openai", "openai"]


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
    _, model = structured_call(ClarityAssessment, PROMPT, purpose="quality")
    assert model == FALLBACK
    assert len(primary.prompts) == 1


def test_all_three_attempts_failing_raises_with_every_failure(
    install_models: InstallModels,
) -> None:
    bad = INVALID_REPLIES["plain text, no tool call"]
    last = TimeoutError("fallback timed out")
    install_models([bad, bad], [last])
    with pytest.raises(StructuredCallError) as info:
        structured_call(ClarityAssessment, PROMPT, purpose="quality")
    error = info.value
    assert len(error.failures) == 3
    assert [f.split(":")[0] for f in error.failures] == ["anthropic", "anthropic", "openai"]
    assert "No valid ClarityAssessment after 3 attempt(s)" in str(error)
    assert error.__cause__ is last


def test_a_one_model_chain_raises_after_two_invalid_replies(
    install_models: InstallModels,
) -> None:
    os.environ["QUALITY_MODELS"] = PRIMARY
    bad = INVALID_REPLIES["wrong type"]
    primary, _ = install_models([bad, bad])
    with pytest.raises(StructuredCallError) as info:
        structured_call(ClarityAssessment, PROMPT, purpose="quality")
    assert len(info.value.failures) == 2
    assert len(primary.prompts) == 2


def test_a_one_model_chain_raises_after_one_api_error(
    install_models: InstallModels,
) -> None:
    os.environ["QUALITY_MODELS"] = PRIMARY
    install_models([ConnectionError("down")])
    with pytest.raises(StructuredCallError) as info:
        structured_call(ClarityAssessment, PROMPT, purpose="quality")
    assert info.value.failures == ["anthropic:quality-model: ConnectionError: down"]


def test_each_failed_attempt_is_logged_as_a_warning(
    install_models: InstallModels, caplog: pytest.LogCaptureFixture
) -> None:
    install_models([INVALID_REPLIES["wrong type"], TimeoutError("slow")], [VALID])
    with caplog.at_level(logging.WARNING, logger="scout.llm"):
        structured_call(ClarityAssessment, PROMPT, purpose="quality")
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 2
    assert all("ClarityAssessment" in w for w in warnings)
    assert "TimeoutError: slow" in warnings[1]


def test_long_failure_text_keeps_its_head_and_its_reason(install_models: InstallModels) -> None:
    """A parser error echoes the reply first and names the problem last; both must survive."""
    echoed = "Failed to parse BriefDraft from completion {" + "x" * 5_000 + "}. Got: bad field"
    install_models([RuntimeError(echoed)], [RuntimeError("down")])
    with pytest.raises(StructuredCallError) as info:
        structured_call(ClarityAssessment, PROMPT, purpose="quality")
    failure = info.value.failures[0]
    assert len(failure) < 400
    assert "Failed to parse BriefDraft" in failure
    assert failure.endswith("Got: bad field")


def test_structured_call_reports_config_problems_as_config_errors(
    valid_env: dict[str, str],
) -> None:
    """Config problems surface as ConfigError, which nodes can report, not as AttributeError."""
    del os.environ["ANTHROPIC_API_KEY"]
    with pytest.raises(ConfigError, match="ANTHROPIC_API_KEY is missing"):  # before any call
        structured_call(ClarityAssessment, PROMPT, purpose="quality")


# ---------------------------------------------------------------------------
# Pacing
# ---------------------------------------------------------------------------
class FakeTime:
    """Deterministic clock: sleeping advances time instead of waiting."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def test_a_runs_few_calls_never_wait() -> None:
    """Six calls (intake, plan, three fetches, the brief) stay under 10 a minute: no sleep."""
    fake = FakeTime()
    pacer = CallPacer(10, 2, clock=fake.clock, sleep=fake.sleep)
    for _ in range(6):
        with pacer.slot("google:flash-lite"):
            fake.now += 1
    assert fake.sleeps == []


def test_the_call_past_the_per_minute_limit_waits_for_the_window() -> None:
    fake = FakeTime()
    pacer = CallPacer(3, 2, clock=fake.clock, sleep=fake.sleep)
    starts = []
    for _ in range(5):
        with pacer.slot("google:flash"):
            starts.append(fake.now)
    assert starts == [0.0, 0.0, 0.0, 60.0, 60.0]


def test_pacer_does_not_delay_a_different_model() -> None:
    fake = FakeTime()
    pacer = CallPacer(1, 2, clock=fake.clock, sleep=fake.sleep)
    with pacer.slot("google:flash"):
        pass
    with pacer.slot("groq:gpt-oss"):
        pass
    assert fake.sleeps == []


def test_old_starts_leave_the_window() -> None:
    fake = FakeTime()
    pacer = CallPacer(1, 2, clock=fake.clock, sleep=fake.sleep)
    with pacer.slot("m"):
        fake.now += 61
    with pacer.slot("m"):
        pass
    assert fake.sleeps == []


def test_pacer_semaphore_caps_concurrent_requests() -> None:
    pacer = CallPacer(0, 2)
    with pacer.slot("a"), pacer.slot("b"):
        assert pacer._semaphore.acquire(blocking=False) is False


def test_every_attempt_is_paced(
    install_models: InstallModels, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Repair retries and fallback requests go through the pacer too."""
    seen: list[str] = []
    pacer = CallPacer(0, 2)
    original = pacer.slot
    monkeypatch.setattr(pacer, "slot", lambda model: (seen.append(model), original(model))[1])
    monkeypatch.setattr("scout.llm.get_pacer", lambda: pacer)
    bad = INVALID_REPLIES["wrong type"]
    install_models([bad, bad], [VALID])
    structured_call(ClarityAssessment, PROMPT, purpose="quality")
    assert seen == [PRIMARY, PRIMARY, FALLBACK]


# ---------------------------------------------------------------------------
# Token estimates and splitting
# ---------------------------------------------------------------------------
class Tiny(BaseModel):
    ok: bool


def build(items: Sequence[str]) -> list[BaseMessage]:
    return [SystemMessage(content="Extract fields."), HumanMessage(content="\n".join(items))]


def test_estimate_counts_messages_and_schema() -> None:
    empty = estimate_tokens([], Tiny)
    with_text = estimate_tokens([HumanMessage(content="x" * 400)], Tiny)
    assert empty > 0, "the schema itself is sent as a tool definition"
    assert with_text - empty == 100 + 8


def test_split_keeps_every_chunk_under_the_limit_and_preserves_order() -> None:
    items = [f"posting {i}: " + "x" * 600 for i in range(50)]
    chunks = split_to_fit(items, build, BatchExtraction, max_tokens=2000)
    assert len(chunks) > 1
    assert [item for chunk in chunks for item in chunk] == items
    assert all(estimate_tokens(build(chunk), BatchExtraction) <= 2000 for chunk in chunks)


def test_split_returns_one_chunk_when_everything_fits() -> None:
    assert split_to_fit(["a", "b"], build, Tiny, max_tokens=6000) == [["a", "b"]]


def test_an_item_too_big_on_its_own_still_gets_a_chunk() -> None:
    """Tricky case: never drop data silently; the provider decides and failures are reported."""
    chunks = split_to_fit(["small", "x" * 30_000, "small too"], build, Tiny, max_tokens=1000)
    assert chunks == [["small"], ["x" * 30_000], ["small too"]]


def test_split_of_nothing_is_nothing() -> None:
    assert split_to_fit([], build, Tiny, max_tokens=1000) == []


# ---------------------------------------------------------------------------
# batched_structured_call
# ---------------------------------------------------------------------------
POSTINGS = [f"posting-{i}: " + "requirements " * 60 for i in range(12)]
EXTRACTION = {"items": [{"posting_id": "x", "is_relevant": True}]}


def test_primary_takes_the_whole_batch_in_one_request(install_models: InstallModels) -> None:
    primary, fallback = install_models([EXTRACTION])
    outcome = batched_structured_call(BatchExtraction, POSTINGS, build, purpose="fast")
    assert (len(outcome.results), outcome.models_used, outcome.failed_items) == (1, [FAST], 0)
    assert len(primary.prompts) == 1
    assert len(fallback.prompts) == 0


GROQ = "groq:fallback-model"


def use_groq_second(max_tokens: str = "1500") -> None:
    """Groq is the token-limited provider, so only it gets the batch in chunks."""
    os.environ |= {"FAST_MODELS": f"{FAST},{GROQ}", "GROQ_API_KEY": "gsk-test"}
    os.environ["GROQ_MAX_REQUEST_TOKENS"] = max_tokens


def test_groq_gets_the_batch_in_token_sized_chunks(
    install_models: InstallModels,
) -> None:
    use_groq_second()
    expected = split_to_fit(POSTINGS, build, BatchExtraction, 1500)
    assert len(expected) > 1, "test needs a batch that must be split"
    primary, fallback = install_models(
        [RuntimeError("Error code: 503")], [EXTRACTION] * len(expected)
    )
    outcome = batched_structured_call(BatchExtraction, POSTINGS, build, purpose="fast")
    assert len(primary.prompts) == 1, "API errors skip the repair retry"
    assert len(fallback.prompts) == len(expected)
    assert all(estimate_tokens(p, BatchExtraction) <= 1500 for p in fallback.prompts)
    sent = [line for p in fallback.prompts for line in str(p[-1].content).split("\n")]
    assert sent == POSTINGS, "every posting is sent exactly once, in order"
    assert (len(outcome.results), outcome.failed_items) == (len(expected), 0)
    assert outcome.models_used == [GROQ] * len(expected)


def test_a_model_without_a_token_limit_takes_the_batch_whole(
    install_models: InstallModels,
) -> None:
    _, second = install_models([TimeoutError("down")], [EXTRACTION])
    outcome = batched_structured_call(BatchExtraction, POSTINGS, build, purpose="fast")
    assert len(second.prompts) == 1
    assert outcome.models_used == [FALLBACK]


def test_a_failed_last_chunk_loses_only_its_own_items(install_models: InstallModels) -> None:
    use_groq_second()
    chunks = split_to_fit(POSTINGS, build, BatchExtraction, 1500)
    replies: list[Any] = [EXTRACTION] * len(chunks)
    replies[1] = RuntimeError("Error code: 429 - rate_limit_exceeded")
    install_models([TimeoutError("primary down")], replies)
    outcome = batched_structured_call(BatchExtraction, POSTINGS, build, purpose="fast")
    assert len(outcome.results) == len(chunks) - 1
    assert outcome.failed_items == len(chunks[1])
    assert len(outcome.failures) == 2
    assert "429" in outcome.failures[1]


def test_invalid_primary_output_is_repaired_before_falling_back(
    install_models: InstallModels,
) -> None:
    primary, fallback = install_models([{"items": "nope"}, EXTRACTION])
    outcome = batched_structured_call(BatchExtraction, POSTINGS, build, purpose="fast")
    assert (len(primary.prompts), len(fallback.prompts)) == (2, 0)
    assert outcome.models_used == [FAST]


def test_a_failed_chunk_passes_to_the_next_model(install_models: InstallModels) -> None:
    use_groq_second()
    os.environ["FAST_MODELS"] += ",openai:third-model"
    chunks = split_to_fit(POSTINGS, build, BatchExtraction, 1500)
    replies: list[Any] = [EXTRACTION] * len(chunks)
    replies[1] = ConnectionError("chunk lost")
    _, _, third = install_models([TimeoutError("down")], replies, [EXTRACTION])
    outcome = batched_structured_call(BatchExtraction, POSTINGS, build, purpose="fast")
    assert str(third.prompts[0][-1].content).split("\n") == chunks[1]
    assert outcome.failed_items == 0
    assert outcome.models_used == [GROQ] * (len(chunks) - 1) + ["openai:third-model"]


def test_a_one_model_chain_reports_a_failed_batch_without_raising(
    install_models: InstallModels,
) -> None:
    os.environ["FAST_MODELS"] = FAST
    install_models([ConnectionError("down")])
    outcome = batched_structured_call(BatchExtraction, POSTINGS, build, purpose="fast")
    assert (outcome.results, outcome.failed_items) == ([], len(POSTINGS))
    assert outcome.failures == ["anthropic:fast-model: ConnectionError: down"]


def test_purpose_selects_its_chain_and_only_quality_models_hand_over_fast(
    install_models: InstallModels, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[tuple[str, bool]] = []
    first, _ = install_models([VALID, VALID])

    def record(spec: ModelSpec, quick: bool = False) -> ScriptedChatModel:
        asked.append((spec.label, quick))
        return first

    monkeypatch.setattr("scout.llm.get_llm", record)
    structured_call(ClarityAssessment, PROMPT, purpose="fast")
    structured_call(ClarityAssessment, PROMPT, purpose="quality")
    assert asked == [(FAST, False), (PRIMARY, True)]


def test_the_last_quality_model_keeps_its_full_timeout(
    install_models: InstallModels, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[bool] = []
    _, second = install_models([], [VALID])
    blocked = TimeoutError("first down")

    def record(spec: ModelSpec, quick: bool = False) -> ScriptedChatModel:
        asked.append(quick)
        if spec.label == PRIMARY:
            raise blocked
        return second

    monkeypatch.setattr("scout.llm.get_llm", record)
    structured_call(ClarityAssessment, PROMPT, purpose="quality")
    assert asked == [True, False]


# ---------------------------------------------------------------------------
# Groq: JSON-schema output instead of a tool call
# ---------------------------------------------------------------------------

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


def _groq_reply(content: str) -> dict[str, Any]:
    message = {"role": "assistant", "content": content}
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 0,
        "model": "openai/gpt-oss-120b",
        "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }


@respx.mock
def test_groq_is_asked_for_a_json_schema_not_a_tool_call() -> None:
    """gpt-oss-120b invented a 'write_brief' tool on real runs; with no tools bound it can't."""
    route = respx.post(GROQ_URL).mock(
        return_value=httpx.Response(200, json=_groq_reply(json.dumps(VALID)))
    )
    llm = ChatGroq(model="openai/gpt-oss-120b", api_key=SecretStr("test"), max_retries=0)
    result = _invoke_structured(llm, ClarityAssessment, PROMPT, check=None)
    body = json.loads(route.calls.last.request.content)
    assert result.is_clear is True
    assert "tools" not in body
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["name"] == "ClarityAssessment"


@respx.mock
def test_groq_json_that_breaks_the_schema_is_invalid_output() -> None:
    respx.post(GROQ_URL).mock(
        return_value=httpx.Response(200, json=_groq_reply('{"is_clear": "maybe"}'))
    )
    llm = ChatGroq(model="openai/gpt-oss-120b", api_key=SecretStr("test"), max_retries=0)
    with pytest.raises(InvalidOutputError):
        _invoke_structured(llm, ClarityAssessment, PROMPT, check=None)
