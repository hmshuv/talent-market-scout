"""Tests for scout.model_quota and how the model chain skips models out of quota.

Errors are the real SDK types (google-genai ClientError, an httpx response with Retry-After),
and time is a fake clock, so reset times are exact and nothing sleeps.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
from google.genai.errors import ClientError
from langchain_core.messages import HumanMessage

from scout import model_quota
from scout.llm import StructuredCallError, structured_call
from scout.model_quota import Exhaustion, QuotaLedger, next_pacific_midnight, quota_reset
from scout.schemas import ClarityAssessment
from tests.fakes import InstallModels

NOON_PST = datetime(2026, 12, 12, 20, 0, tzinfo=UTC)  # 12:00 in Los Angeles (UTC-8)
NOON_PDT = datetime(2026, 7, 1, 19, 0, tzinfo=UTC)  # 12:00 in Los Angeles (UTC-7)

FIRST = "anthropic:quality-model"
SECOND = "openai:fallback-model"
PROMPT = [HumanMessage(content="Data Analyst, Bangalore")]
VALID = {"is_clear": True, "parsed": {"raw_text": "Data Analyst, Bangalore"}}


def gemini_429(quota_id: str, retry_delay: str | None = "39s") -> Exception:
    """The error google-genai raises, wrapped the way langchain-google-genai wraps it."""
    details: list[dict[str, object]] = [
        {
            "@type": "type.googleapis.com/google.rpc.QuotaFailure",
            "violations": [{"quotaId": quota_id}],
        }
    ]
    if retry_delay is not None:
        details.append(
            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": retry_delay}
        )
    body = {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "details": details}}
    try:
        raise ClientError(429, body)
    except ClientError as cause:
        try:
            raise RuntimeError("Error calling model 'gemini-3.8-flash' (429)") from cause
        except RuntimeError as wrapped:
            return wrapped


DAILY = "GenerateRequestsPerDayPerProjectPerModel-FreeTier"
PER_MINUTE = "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"


class StatusError(Exception):
    """Shaped like openai/anthropic/groq APIStatusError: status_code plus the httpx response."""

    def __init__(self, status: int, headers: dict[str, str]) -> None:
        super().__init__(f"Error code: {status}")
        self.status_code = status
        self.response = httpx.Response(status, headers=headers)


# ---------------------------------------------------------------------------
# When a model comes back
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("now", "midnight"),
    [
        (NOON_PST, datetime(2026, 12, 13, 8, 0, tzinfo=UTC)),
        (NOON_PDT, datetime(2026, 7, 2, 7, 0, tzinfo=UTC)),
        (datetime(2026, 12, 13, 7, 59, tzinfo=UTC), datetime(2026, 12, 13, 8, 0, tzinfo=UTC)),
    ],
    ids=["winter", "summer", "a-minute-before-midnight"],
)
def test_daily_quota_resets_at_the_next_midnight_pacific(now: datetime, midnight: datetime) -> None:
    assert next_pacific_midnight(now) == midnight
    assert quota_reset(gemini_429(DAILY), now) == Exhaustion(midnight, "daily quota")


def test_daily_quota_wins_over_a_short_retry_delay() -> None:
    """Gemini adds a RetryInfo of seconds even when the day's quota is gone."""
    exhausted = quota_reset(gemini_429(DAILY, "39s"), NOON_PST)
    assert exhausted == Exhaustion(next_pacific_midnight(NOON_PST), "daily quota")


def test_a_per_minute_quota_waits_for_its_retry_delay() -> None:
    exhausted = quota_reset(gemini_429(PER_MINUTE, "39s"), NOON_PST)
    assert exhausted == Exhaustion(NOON_PST + timedelta(seconds=39), "rate limit, retry after 39s")


def test_retry_after_header_sets_the_reset() -> None:
    error = StatusError(429, {"retry-after": "30"})
    assert quota_reset(error, NOON_PST) == Exhaustion(
        NOON_PST + timedelta(seconds=30), "rate limit, retry after 30s"
    )


@pytest.mark.parametrize(
    "error",
    [
        TimeoutError("Request timed out"),
        StatusError(429, {}),
        StatusError(503, {"retry-after": "30"}),
        gemini_429(PER_MINUTE, retry_delay=None),
        StatusError(429, {"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"}),
    ],
    ids=["timeout", "429-without-reset", "503", "gemini-without-delay", "http-date"],
)
def test_errors_that_do_not_say_when_they_end_are_not_quota(error: Exception) -> None:
    assert quota_reset(error, NOON_PST) is None


# ---------------------------------------------------------------------------
# The ledger
# ---------------------------------------------------------------------------
class FakeClock:
    def __init__(self, now: datetime) -> None:
        self.now = now

    def __call__(self) -> datetime:
        return self.now


def test_a_model_is_blocked_until_its_reset_and_free_after(tmp_path: Path) -> None:
    clock = FakeClock(NOON_PST)
    ledger = QuotaLedger(tmp_path / "quota.sqlite", clock)
    reset = next_pacific_midnight(NOON_PST)
    ledger.record(FIRST, reset, "daily quota")
    clock.now = reset - timedelta(seconds=1)
    blocked = ledger.blocked(FIRST)
    assert blocked is not None
    assert blocked.until == reset
    clock.now = reset
    assert ledger.blocked(FIRST) is None


def test_the_later_reset_is_kept(tmp_path: Path) -> None:
    ledger = QuotaLedger(tmp_path / "quota.sqlite", FakeClock(NOON_PST))
    midnight = next_pacific_midnight(NOON_PST)
    ledger.record(FIRST, midnight, "daily")
    ledger.record(FIRST, NOON_PST + timedelta(seconds=30), "per minute")
    assert ledger.active()[FIRST].until == midnight


def test_the_ledger_is_shared_across_instances(tmp_path: Path) -> None:
    """Separate CLI runs are separate processes: the file, not memory, is the record."""
    path = tmp_path / "quota.sqlite"
    QuotaLedger(path, FakeClock(NOON_PST)).record(FIRST, NOON_PST + timedelta(hours=1), "x")
    assert QuotaLedger(path, FakeClock(NOON_PST)).blocked(FIRST) is not None


def test_a_skip_is_announced_once_per_run(tmp_path: Path) -> None:
    ledger = QuotaLedger(tmp_path / "quota.sqlite")
    assert [ledger.first_notice("run-1", FIRST) for _ in range(3)] == [True, False, False]
    assert ledger.first_notice("run-2", FIRST) is True


# ---------------------------------------------------------------------------
# The chain skips models out of quota
# ---------------------------------------------------------------------------
@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    fake = FakeClock(NOON_PST)
    ledger = QuotaLedger(Path(".cache/model_quota.sqlite"), fake)
    monkeypatch.setattr("scout.llm.get_quota_ledger", lambda: ledger)
    return fake


def test_an_exhausted_model_is_skipped_until_midnight_pacific(
    install_models: InstallModels, clock: FakeClock, caplog: pytest.LogCaptureFixture
) -> None:
    first, _ = install_models([gemini_429(DAILY), VALID], [VALID, VALID])
    with caplog.at_level(logging.WARNING, logger="scout.llm"):
        assert structured_call(ClarityAssessment, PROMPT, purpose="quality")[1] == SECOND
        assert structured_call(ClarityAssessment, PROMPT, purpose="quality")[1] == SECOND
    assert len(first.prompts) == 1, "the second call skipped the exhausted model"
    skips = [r for r in caplog.records if r.getMessage().startswith("Skipping")]
    assert len(skips) == 1, "logged once per run, not once per call"
    assert "until 13 Dec 2026 08:00 UTC" in skips[0].getMessage()

    clock.now = next_pacific_midnight(NOON_PST)
    assert structured_call(ClarityAssessment, PROMPT, purpose="quality")[1] == FIRST


def test_a_timeout_does_not_trip_the_skip(install_models: InstallModels, clock: FakeClock) -> None:
    first, _ = install_models([TimeoutError("slow"), VALID], [VALID])
    structured_call(ClarityAssessment, PROMPT, purpose="quality")
    assert structured_call(ClarityAssessment, PROMPT, purpose="quality")[1] == FIRST
    assert len(first.prompts) == 2


def test_every_model_out_of_quota_raises_naming_each_reset(
    install_models: InstallModels, clock: FakeClock
) -> None:
    install_models([gemini_429(DAILY)], [StatusError(429, {"retry-after": "600"})])
    with pytest.raises(StructuredCallError):
        structured_call(ClarityAssessment, PROMPT, purpose="quality")
    with pytest.raises(StructuredCallError) as info:
        structured_call(ClarityAssessment, PROMPT, purpose="quality")
    first, second = info.value.failures
    assert first.startswith(f"{FIRST}: skipped, quota used up until 13 Dec 2026 08:00 UTC")
    assert second.startswith(f"{SECOND}: skipped, quota used up until 12 Dec 2026 20:10 UTC")


def test_a_broken_ledger_never_blocks_a_call(
    install_models: InstallModels, monkeypatch: pytest.MonkeyPatch
) -> None:
    Path("not-a-dir").write_text("")
    ledger = QuotaLedger(Path("not-a-dir/quota.sqlite"))
    monkeypatch.setattr("scout.llm.get_quota_ledger", lambda: ledger)
    install_models([gemini_429(DAILY)], [VALID])
    assert structured_call(ClarityAssessment, PROMPT, purpose="quality")[1] == SECOND


def test_the_default_ledger_lives_in_the_cache_folder() -> None:
    assert model_quota.get_quota_ledger().path == Path(".cache/model_quota.sqlite")
