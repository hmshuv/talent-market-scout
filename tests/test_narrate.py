"""Narration: one plain sentence per trace event, from the event's own data, no jargon."""

from __future__ import annotations

import re
from typing import Any

import pytest

from scout import llm
from scout.llm import structured_call
from scout.narrate import narrate
from scout.schemas import ClarityAssessment
from tests.fakes import InstallModels
from tests.test_deadlines import PROMPT, VALID

JARGON = re.compile(r"\b(?:hit|miss|cache|ms|latency|gemini|groq|openai|search_jobs)\b", re.I)


def row(event: str, **data: Any) -> dict[str, Any]:
    return {"node": "fetch", "event": event, "message": "", **data}


@pytest.mark.parametrize(
    ("event", "expected"),
    [
        (
            row(
                "tool",
                tool="search_jobs",
                args={
                    "title_variants": ["software engineer", "developer"],
                    "location": "Texas",
                    "country": "us",
                    "location_scope": "region",
                    "max_days_old": 30,
                },
            ),
            "Searched for 'software engineer' and 'developer' in the state or region of Texas, "
            "US, posted in the last 30 days.",
        ),
        (
            row(
                "tool",
                tool="search_jobs",
                args={
                    "title_variants": ["ml intern"],
                    "country": "in",
                    "location_scope": "country",
                    "remote": True,
                    "max_days_old": 90,
                },
            ),
            "Searched for 'ml intern' in all of India, remote roles only, posted in the last "
            "90 days.",
        ),
        (
            row("found", postings=60, duplicates=2, relevant=48, total=60),
            "Found 60 new postings after removing 2 duplicates listed on two sources; 48 of 60 "
            "so far match the role.",
        ),
        (
            row("cache", cache="extraction", hits=["a", "b"], misses=[]),
            "All 2 postings were read on an earlier run, so those readings are reused.",
        ),
        (
            row("cache", cache="extraction", hits=["a"], misses=["b", "c"]),
            "Reading 2 postings; 1 was read on an earlier run, so those readings are reused.",
        ),
        (
            row("ask", topics=["location"], reasons=["Cambridge could be in the UK or the US."]),
            "I need one more detail before searching: Cambridge could be in the UK or the US.",
        ),
        (row("ask", topics=["role"], reasons=[]), "I need to know the role before searching."),
        (
            row("fallback", reason="slow", model="groq:openai/gpt-oss-120b"),
            "The first model was slow, so a backup model took over.",
        ),
        (
            row("reasoning", message="Data analysts are also listed as BI analysts."),
            "Data analysts are also listed as BI analysts.",
        ),
        (
            {"node": "compute_metrics", "event": "start", "message": "compute_metrics started"},
            "Computing every figure in code from the postings.",
        ),
    ],
)
def test_each_event_reads_as_a_plain_sentence(event: dict[str, Any], expected: str) -> None:
    assert narrate(event) == expected
    assert not JARGON.search(expected)


@pytest.mark.parametrize(
    "event",
    [
        row("model", model="google:gemini-3.5-flash-lite", latency_ms=1017.0, ok=True),
        row("model_failure", message="StalledError", model="google:gemini-3.5-flash-lite"),
        row("cache", cache="adzuna", served="fixture", hit=True),
        row("finish", status="done", latency_ms=3.0),
        row("memory_read", message="prefs miss", hit=False),
        {"node": "merge", "event": "start", "message": "merge started"},
    ],
)
def test_technical_events_have_no_narration(event: dict[str, Any]) -> None:
    """Model names, timings and cache stats stay behind 'Technical details'."""
    assert narrate(event) is None


def test_a_backup_that_answers_is_recorded_with_why(
    install_models: InstallModels, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(llm, "emit", lambda kind, msg, **data: events.append((kind, data)))
    install_models(["not json"] * 2, [VALID])
    structured_call(ClarityAssessment, PROMPT, purpose="fast")
    assert ("fallback", {"model": "openai:fallback-model", "reason": "invalid"}) in events


def test_no_fallback_is_claimed_when_the_first_model_answers(
    install_models: InstallModels, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []
    monkeypatch.setattr(llm, "emit", lambda kind, msg, **data: events.append(kind))
    install_models([VALID])
    structured_call(ClarityAssessment, PROMPT, purpose="fast")
    assert "fallback" not in events
