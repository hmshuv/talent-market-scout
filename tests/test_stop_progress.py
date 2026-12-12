"""The stop notice (what was understood, what is missing, two working examples) and progress."""

from __future__ import annotations

import logging
from typing import Any

import pytest
from pydantic import ValidationError

from scout.nodes.stop import MISSING_LOCATION, MISSING_ROLE, build_stop_notice, format_stop_notice
from scout.progress import report
from scout.schemas import QA, HiringRequest, StopNotice
from scout.state import ScoutState


def state(rounds: int = 2, **request: Any) -> ScoutState:
    answers = [QA(question="Which city?", answer="no idea")] * rounds
    return {
        "request": HiringRequest(raw_text="x", **request),
        "clarify_rounds": rounds,
        "clarifications": answers,
    }


def test_role_known_location_missing() -> None:
    notice = build_stop_notice(state(role="Data Analyst", seniority="senior"))
    assert notice.reason == "still_unclear"
    assert notice.understood == ["Role: Data Analyst", "Seniority: senior", "Answers given: 2"]
    assert notice.missing == [MISSING_LOCATION]
    assert notice.example_requests == ["Data Analyst, Bangalore", "Data Analyst, London"]


def test_supported_location_known_role_missing() -> None:
    notice = build_stop_notice(state(location="Pune", country_code="in", work_mode="remote"))
    assert notice.understood == ["Location: Pune, India", "Work mode: remote", "Answers given: 2"]
    assert notice.missing == [MISSING_ROLE]
    assert notice.example_requests == ["Data Analyst, Pune", "Backend Engineer, Pune"]


def test_unsupported_location_is_named_and_not_reused_in_examples() -> None:
    notice = build_stop_notice(state(role="Analyst", location="Berlin"))
    assert notice.understood[1] == "Location: Berlin"
    assert notice.missing[0].startswith("A location we can search: 'Berlin' is outside India")
    assert notice.example_requests == ["Analyst, Bangalore", "Analyst, London"]


def test_intake_failure_is_reported_as_not_understood() -> None:
    notice = build_stop_notice(state(rounds=0))
    assert notice.reason == "not_understood"
    assert notice.understood == []
    assert notice.missing == [MISSING_ROLE, MISSING_LOCATION]
    assert "could not be interpreted" in notice.message


def test_terminal_rendering_lists_every_part() -> None:
    text = format_stop_notice(build_stop_notice(state(rounds=0)))
    assert text.splitlines() == [
        "No search was run: the request could not be interpreted (see run notes).",
        "",
        "What I understood:",
        "  - Nothing specific enough to search yet.",
        "",
        "What is still missing:",
        f"  - {MISSING_ROLE}",
        f"  - {MISSING_LOCATION}",
        "",
        "Try a request like:",
        '  - "Data Analyst, Bangalore"',
        '  - "Backend Engineer, London"',
    ]


def test_notice_requires_exactly_two_examples() -> None:
    with pytest.raises(ValidationError):
        StopNotice(reason="still_unclear", message="m", missing=["x"], example_requests=["a"])


def test_progress_outside_a_graph_only_logs(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger="scout.progress"):
        report("fetch", "Analysing batch 2/3")
    assert caplog.messages == ["[fetch] Analysing batch 2/3"]
