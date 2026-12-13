"""The terminal runner: edit parsing, a full scripted run, the stop notice and exit codes."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

from scout import cli
from scout.graph import build_graph, memory_checkpointer
from tests.fakes import InstallModels, InstallSearch
from tests.test_graph import CLEAR, EXTRACTION, PLAN, VAGUE, search


def test_parse_plan_edits() -> None:
    assert cli.parse_plan_edits("") == {}
    assert cli.parse_plan_edits(
        " max_days_old = 60 ; title_variants=data analyst, bi analyst;"
    ) == {
        "max_days_old": "60",
        "title_variants": ["data analyst", "bi analyst"],
    }


@pytest.mark.parametrize("text", ["60", "=60", "max_days_old=60; pune"])
def test_parse_plan_edits_rejects_pieces_without_a_field(text: str) -> None:
    with pytest.raises(ValueError, match="is not field=value"):
        cli.parse_plan_edits(text)


def scripted(answers: list[str]) -> tuple[Any, list[str]]:
    replies: Iterator[str] = iter(answers)
    said: list[str] = []
    return (lambda prompt: next(replies)), said


def test_full_run_prints_progress_asks_and_summarises(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    install_models([VAGUE, CLEAR, PLAN, search(60), *EXTRACTION])
    searcher = fake_search(50)
    ask, said = scripted(["Bangalore", "nonsense", "max_days_old=60"])
    cli.run(build_graph(checkpointer=memory_checkpointer()), "data analyst", ask, said.append)
    output = "\n".join(said)
    assert "  · Reading the request" in output
    assert "A few questions first (round 1 of 2):" in output
    assert "Could not read that ('nonsense' is not field=value)" in output
    assert searcher.searches[0].max_days_old == 60
    assert "50 fetched (50 before dedupe), 50 relevant by title." in output
    assert "Analysed: 50 relevant postings, 0 usable salaries. Outlook: " in output
    assert "  Plan edit: max_days_old: 30 -> 60" in output


def test_pressing_enter_approves_the_plan(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    install_models([CLEAR, PLAN, search(), *EXTRACTION])
    searcher = fake_search(50)
    ask, said = scripted([""])
    values = cli.run(build_graph(checkpointer=memory_checkpointer()), "x", ask, said.append)
    assert searcher.searches[0].max_days_old == 30
    assert values.get("plan_edits", []) == []


def test_stop_notice_and_run_notes_are_shown(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    install_models([VAGUE, VAGUE, VAGUE])
    fake_search()
    ask, said = scripted(["no idea", "still no idea"])
    cli.run(build_graph(checkpointer=memory_checkpointer()), "data analyst", ask, said.append)
    output = "\n".join(said)
    assert "What is still missing:" in output
    assert "No searches have been recorded yet." in output
    assert "Caveats:\n  - Stopped: no usable country after 2 clarification rounds." in output
    assert (
        "Questions and your answers:\n  - Where should we search? India · US · UK -> no idea"
        in output
    )


def test_config_problem_exits_2_without_a_traceback(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["Data Analyst, Bangalore"]) == 2
    err = capsys.readouterr().err
    assert "Configuration problem. Fix these in .env (see .env.example)" in err
    assert "Traceback" not in err


def test_ctrl_d_at_the_prompt_cancels_cleanly(
    valid_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_input(prompt: str) -> str:
        raise EOFError

    monkeypatch.setattr("builtins.input", no_input)
    assert cli.main([]) == 130
