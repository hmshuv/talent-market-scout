"""The stop notice (what was understood, every question with its answer, what is missing, two
working examples that keep the understood level, work mode and country) and progress."""

from __future__ import annotations

import logging
from typing import Any

import pytest
from pydantic import ValidationError

from scout.config import get_source_settings
from scout.nodes.stop import (
    MISSING_COUNTRY,
    MISSING_ROLE,
    TRY_AGAIN,
    build_stop_notice,
    format_stop_notice,
)
from scout.progress import report
from scout.schemas import QA, HiringRequest, StopNotice
from scout.state import ScoutState


@pytest.fixture(autouse=True)
def live_examples(monkeypatch: pytest.MonkeyPatch) -> None:
    """Live suggestions keep the request. Replay coverage lives in test_library."""
    monkeypatch.setattr("scout.nodes.stop.replay_only", lambda: False)


def state(rounds: int = 2, **request: Any) -> ScoutState:
    answers = [QA(question="Which country?", answer="no idea", about="location")] * rounds
    return {
        "request": HiringRequest(raw_text="x", **request),
        "clarify_rounds": rounds,
        "clarifications": answers,
    }


def test_role_known_country_missing() -> None:
    notice = build_stop_notice(state(role="Data Analyst", seniority="senior"))
    assert notice.reason == "still_unclear"
    assert notice.understood == ["Role: Data Analyst", "Seniority: senior"]
    assert notice.missing == [MISSING_COUNTRY]
    assert notice.example_requests == [
        "Senior Data Analyst, Bangalore", "Senior Data Analyst, London",
    ]  # fmt: skip


def test_every_question_is_listed_with_its_answer() -> None:
    notice = build_stop_notice(state(role="Data Analyst"))
    assert [(qa.question, qa.answer) for qa in notice.answers] == [
        ("Which country?", "no idea")
    ] * 2


def test_examples_keep_the_level_work_mode_and_country() -> None:
    """The case that stopped on 'missing a city': country known, role still unclear."""
    notice = build_stop_notice(
        state(role="AI Engineer", seniority="intern", work_mode="remote", location="India",
              location_scope="country", country_code="in",
              preferences=["pre-placement offer (PPO)"])
    )  # fmt: skip
    assert notice.understood == [
        "Role: AI Engineer", "Location: all of India", "Seniority: intern",
        "Work mode: remote", "Preferences: pre-placement offer (PPO)",
    ]  # fmt: skip
    assert notice.example_requests == [
        "AI Engineer Intern, remote, India", "AI Engineer Intern, remote, Bangalore",
    ]  # fmt: skip


def test_supported_location_known_role_missing() -> None:
    notice = build_stop_notice(state(location="Pune", country_code="in", work_mode="remote"))
    assert notice.understood == ["Location: Pune, India", "Work mode: remote"]
    assert notice.missing == [MISSING_ROLE]
    assert notice.example_requests == [
        "Data Analyst, remote, India",
        "Backend Engineer, remote, Pune",
    ]


def test_an_unknown_place_is_named_and_not_reused_in_examples() -> None:
    notice = build_stop_notice(state(role="Analyst", location="Atlantis"))
    assert notice.understood[1] == "Location: Atlantis"
    assert notice.missing[0] == (
        "A place we can search: 'Atlantis' isn't a country we know, or could be in more than one."
    )
    assert notice.example_requests == ["Analyst, Bangalore", "Analyst, London"]


def test_a_country_no_source_covers_says_why_and_offers_the_nearest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Adzuna alone has no Swedish site: say so, never search elsewhere silently, and
    suggest the nearest countries it does cover."""
    monkeypatch.setenv("SOURCES", "adzuna")
    get_source_settings.cache_clear()
    notice = build_stop_notice(
        state(role="Developer Relations", location="Sweden", location_scope="country",
              country_code="se")
    )  # fmt: skip
    assert notice.understood[1] == "Location: all of Sweden"
    assert notice.missing == [
        "We can't search Sweden with our current sources: Adzuna, our only source turned on, "
        "covers 19 countries, and Sweden isn't one of them. Nearest countries we can search: "
        "Poland, Germany, the Netherlands."
    ]
    assert notice.example_requests == [
        "Developer Relations, Poland",
        "Developer Relations, Germany",
    ]


def test_intake_failure_is_reported_as_not_understood() -> None:
    notice = build_stop_notice(state(rounds=0))
    assert notice.reason == "not_understood"
    assert notice.understood == []
    assert notice.missing == [MISSING_ROLE, MISSING_COUNTRY]
    assert "could not be interpreted" in notice.message


def test_busy_models_say_try_again_not_rephrase() -> None:
    """13 Dec 2026: every model at capacity read as 'could not be interpreted', with tips on
    naming a job title, for a request ('remote roles only') no model had even seen."""
    busy: Any = {**state(rounds=0, role="Software Engineer"), "models_unavailable": True}
    notice = build_stop_notice(busy)
    assert notice.reason == "models_unavailable"
    assert "could not be interpreted" not in notice.message
    assert notice.missing == [TRY_AGAIN]
    assert notice.example_requests == [busy["request"].raw_text]
    refining: Any = {**busy, "parent_run": "a" * 32}
    assert build_stop_notice(refining).example_requests == [], "a refinement retries from its brief"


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
        f"  - {MISSING_COUNTRY}",
        "",
        "Try a request like:",
        '  - "Data Analyst, Bangalore"',
        '  - "Backend Engineer, London"',
    ]


@pytest.mark.parametrize("examples", [["a", "b", "c"]])
def test_notice_holds_at_most_two_examples(examples: list[str]) -> None:
    """One is allowed: in replay mode only recorded searches are suggested."""
    with pytest.raises(ValidationError):
        StopNotice(reason="still_unclear", message="m", missing=["x"], example_requests=examples)


def test_progress_outside_a_graph_only_logs(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger="scout.progress"):
        report("fetch", "Analysing batch 2/3")
    assert caplog.messages == ["[fetch] Analysing batch 2/3"]


def test_terminal_rendering_lists_questions_and_answers() -> None:
    text = format_stop_notice(build_stop_notice(state(rounds=1, role="Data Analyst")))
    assert "Questions and your answers:\n  - Which country? -> no idea" in text
