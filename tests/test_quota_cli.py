"""scout-quota: every listed model's state now, from keys and the quota ledger, no calls."""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta

import pytest

from scout import quota_cli
from scout.config import get_settings
from scout.model_quota import Exhaustion, get_quota_ledger


def test_each_listed_model_is_ready_skipped_by_quota_or_keyless(valid_env: dict[str, str]) -> None:
    os.environ["QUALITY_MODELS"] = "anthropic:quality-model,openrouter:deepseek/deepseek-v4.1-flash"
    until = datetime(2026, 12, 14, 8, tzinfo=UTC)
    exhausted = {"anthropic:fast-model": Exhaustion(until, "daily quota")}
    rows = {row.label: row for row in quota_cli.statuses(get_settings(), exhausted)}
    assert rows["anthropic:fast-model"].status == (
        "skipped: quota used up until 14 Dec 2026 08:00 UTC (daily quota)"
    )
    assert rows["openai:fallback-model"].purposes == ("fast",)
    assert rows["anthropic:quality-model"].status == "ready"
    assert rows["openrouter:deepseek/deepseek-v4.1-flash"].status == (
        "no API key (set OPENROUTER_API_KEY): skipped"
    )


def test_main_reads_the_ledger_and_prints_one_line_per_model(
    valid_env: dict[str, str], capsys: pytest.CaptureFixture[str]
) -> None:
    ledger = get_quota_ledger()
    ledger.record("openai:fallback-model", ledger.clock() + timedelta(hours=1), "daily quota")
    assert quota_cli.main() == 0
    out = capsys.readouterr().out
    assert "anthropic:fast-model (fast): ready" in out
    assert "openai:fallback-model (fast, quality): skipped: quota used up until" in out


def test_a_config_problem_exits_2(
    valid_env: dict[str, str], capsys: pytest.CaptureFixture[str]
) -> None:
    del os.environ["FAST_MODELS"]
    assert quota_cli.main() == 2
    assert "FAST_MODELS" in capsys.readouterr().err
