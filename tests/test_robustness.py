"""The robustness set (tests/robustness/requests.yaml) replayed with a mocked model.

Each case scripts the model as a reasonable one would answer: in round one, the expected
parse without the fields it asks about, and questions on exactly the expected topics; after
each answer, the expected parse. Fields listed under code_sets are left out of every reply,
so code must fill them from the user's own words. The test then checks routing, the first
round's questions and every expected field: the code's half of intake, offline. The model's
half is measured live by `uv run scout-eval-intake`.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from scout.config import get_source_settings
from scout.eval_intake import (
    Case,
    describe,
    load_cases,
    problems,
    run_case,
    scripted_replies,
    table,
)
from tests.fakes import InstallModels

CASES = load_cases(Path(__file__).parent / "robustness" / "requests.yaml")


@pytest.fixture(autouse=True)
def shipped_sources(valid_env: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> None:
    """The set's expectations assume .env.example's SOURCES (Adzuna and JSearch), as the
    live eval runs with: which countries are searchable depends on the sources. After
    valid_env, which sets the tests' one-source default."""
    monkeypatch.setenv("SOURCES", "adzuna,jsearch")
    get_source_settings.cache_clear()


replies = scripted_replies


def test_the_set_has_at_least_twenty_cases() -> None:
    assert len(CASES) >= 20


@pytest.mark.parametrize("case", CASES, ids=[case.request for case in CASES])
def test_case_routes_and_parses_as_expected(case: Case, install_models: InstallModels) -> None:
    install_models(replies(case))
    outcome = run_case(case)
    assert problems(outcome) == [], case.why


def test_the_reported_bug_case_reads_as_a_remote_country_wide_intern_search(
    install_models: InstallModels,
) -> None:
    (case,) = [c for c in CASES if c.request == "AI Engineer remote intern + PPO"]
    install_models(replies(case))
    outcome = run_case(case)
    assert outcome.questions == ["Where should we search? India · US · UK"], (
        "one question, never a second for a city"
    )
    assert describe(outcome.request) == (
        "AI Engineer · India (country-wide) · intern · remote · pre-placement offer (PPO)"
    )


def test_a_mismatch_is_reported_in_the_table(install_models: InstallModels) -> None:
    (case,) = [c for c in CASES if c.request == "nurse, Texas"]
    wrong = case.model_copy(update={"expect": {**case.expect, "location_scope": "city"}})
    install_models(replies(case))
    outcome = run_case(wrong)
    assert problems(outcome) == ["location_scope='region', expected 'city'"]
    assert "location_scope='region', expected 'city'" in table([outcome])


def test_repeat_measures_independent_parses(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    install_models: InstallModels,
) -> None:
    from scout import eval_intake

    case = next(c for c in CASES if c.request == "devops")
    model, _ = install_models(replies(case) * 3)
    monkeypatch.setattr(eval_intake, "load_cases", lambda path: [case])
    assert eval_intake.main(["--repeat", "3", "--live"]) == 0
    assert len(model.prompts) == 3
    out = capsys.readouterr().out
    assert "3/3" in out
    assert "Model calls: 3 of 50." in out


def test_the_eval_is_scripted_unless_live_is_asked_for(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    install_models: InstallModels,
) -> None:
    from scout import eval_intake

    model, _ = install_models([])  # any model call would fail the test
    monkeypatch.setattr(eval_intake, "load_cases", lambda path: CASES)
    assert eval_intake.main([]) == 0
    assert model.prompts == []
    assert f"{len(CASES)} of {len(CASES)} cases match" in capsys.readouterr().out


def test_live_stops_before_a_case_the_call_cap_cannot_cover(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    install_models: InstallModels,
) -> None:
    from scout import eval_intake

    case = next(c for c in CASES if c.request == "devops")
    model, _ = install_models(replies(case) * 2)
    monkeypatch.setattr(eval_intake, "load_cases", lambda path: [case, case, case])
    assert eval_intake.main(["--live", "--max-calls", "2"]) == 1
    assert len(model.prompts) == 2, "the cap is never exceeded"
    out = capsys.readouterr().out
    assert "Stopped after 2 cases: --max-calls 2 reached." in out
    assert "Model calls: 2 of 2." in out
