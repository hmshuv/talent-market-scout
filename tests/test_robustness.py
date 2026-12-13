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
from typing import Any

import pytest

from scout.config import get_source_settings
from scout.eval_intake import PLACE_FIELDS, Case, describe, load_cases, problems, run_case, table
from tests.fakes import InstallModels

CASES = load_cases(Path(__file__).parent / "robustness" / "requests.yaml")


@pytest.fixture(autouse=True)
def shipped_sources(valid_env: dict[str, str], monkeypatch: pytest.MonkeyPatch) -> None:
    """The set's expectations assume .env.example's SOURCES (Adzuna and JSearch), as the
    live eval runs with: which countries are searchable depends on the sources. After
    valid_env, which sets the tests' one-source default."""
    monkeypatch.setenv("SOURCES", "adzuna,jsearch")
    get_source_settings.cache_clear()


ASKED_FIELDS = {"role": ("role",), "location": PLACE_FIELDS}


def _parse(case: Case, leave_out: set[str]) -> dict[str, Any]:
    """The expected parse as a model would return it: first alternatives, minus fields."""
    parsed: dict[str, Any] = {"raw_text": case.request}
    for name, value in case.expect.items():
        if name in leave_out or name in case.code_sets:
            continue
        parsed[name] = value[0] if isinstance(value, list) and name != "preferences" else value
    return parsed


def replies(case: Case) -> list[dict[str, Any]]:
    asked = {name for topic in case.asks for name in ASKED_FIELDS[topic]}
    first = {
        "is_clear": not case.asks,
        "questions": [{"about": topic, "text": f"Which {topic}?"} for topic in case.asks],
        "parsed": _parse(case, asked),
    }
    after = {"is_clear": case.route == "plan", "questions": [], "parsed": _parse(case, set())}
    if case.route != "plan":
        after["questions"] = first["questions"]
    return [first, *[after] * len(case.answers)]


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
    assert eval_intake.main(["--repeat", "3"]) == 0
    assert len(model.prompts) == 3
    assert "3/3" in capsys.readouterr().out
