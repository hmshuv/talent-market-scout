"""Stalled providers: each attempt, each node and the run from approval have a time limit.

A scripted model that never answers (HANG) stands in for a hung provider. The limits are
shrunk to fractions of a second; the production values are checked separately.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from typing import Any

import pytest
from langchain_core.messages import HumanMessage, SystemMessage

from scout import config, llm
from scout.llm import StructuredCallError, bounded, node_deadline, structured_call
from scout.schemas import ClarityAssessment
from tests.fakes import HANG, RELEASE, InstallModels, InstallSearch, analyse_or_write
from tests.test_graph import CLEAR, PLAN, new_graph, pause_kind, resume, search, start

PROMPT = [SystemMessage(content="Assess the request."), HumanMessage(content="Data Analyst")]
VALID = {"is_clear": True, "parsed": {"raw_text": "Data Analyst, Bangalore"}}
ATTEMPT, NODE, RUN = 0.2, 0.3, 0.6


@pytest.fixture(autouse=True)
def short_limits(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(llm, "ATTEMPT_TIMEOUT_S", {"fast": ATTEMPT, "quality": ATTEMPT})
    monkeypatch.setattr(llm, "NODE_DEADLINE_S", NODE)
    monkeypatch.setattr(llm, "RUN_DEADLINE_S", RUN)
    RELEASE.clear()
    yield
    RELEASE.set()  # let the abandoned workers finish


def test_production_limits_keep_the_worst_run_under_90s() -> None:
    assert config.ATTEMPT_TIMEOUT_S == {"fast": 30.0, "quality": 45.0}
    assert config.NODE_DEADLINE_S == 60.0
    assert config.RUN_DEADLINE_S + 5 < 90, "headroom for search, metrics and rendering"


def test_a_stalled_model_hands_over_at_its_attempt_limit(install_models: InstallModels) -> None:
    install_models([HANG], [VALID])
    began = time.monotonic()
    _, label = structured_call(ClarityAssessment, PROMPT, purpose="fast")
    assert label == "openai:fallback-model"
    assert ATTEMPT <= time.monotonic() - began < ATTEMPT + 0.3


def test_intake_hands_over_sooner_than_other_fast_nodes(
    install_models: InstallModels, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A person waits on intake (and on each clarify answer it parses): its attempt limit is
    tighter than the fast purpose's, and only inside intake.

    The purpose and node limits are widened far past the cap, so only the cap can end the
    hung attempt, however slow the machine running the test."""
    assert config.INTAKE_ATTEMPT_TIMEOUT_S == 8.0
    short, purpose_limit = 0.1, 5.0
    monkeypatch.setattr(llm, "ATTEMPT_TIMEOUT_S", {"fast": purpose_limit, "quality": 5.0})
    monkeypatch.setattr(llm, "NODE_DEADLINE_S", 4 * purpose_limit)
    install_models([HANG], [VALID])
    node = bounded(lambda state: structured_call(ClarityAssessment, PROMPT, purpose="fast"), short)
    began = time.monotonic()
    _, label = node({})
    assert label == "openai:fallback-model"
    assert short <= time.monotonic() - began < purpose_limit / 2
    assert llm._attempt_cap.get() is None, "the cap ends with the node"


def test_the_graph_gives_intake_the_short_limit(
    monkeypatch: pytest.MonkeyPatch, valid_env: dict[str, str]
) -> None:
    from scout import graph

    seen: list[float | None] = []

    def spy(state: Any) -> Any:
        seen.append(llm._attempt_cap.get())
        raise RuntimeError("stop here")

    monkeypatch.setattr(graph, "intake", spy)
    with pytest.raises(RuntimeError, match="stop here"):
        start(new_graph())
    assert seen == [config.INTAKE_ATTEMPT_TIMEOUT_S]


def test_a_stall_is_not_retried(install_models: InstallModels) -> None:
    first, _ = install_models([HANG, VALID], [HANG])
    with pytest.raises(StructuredCallError) as caught:
        structured_call(ClarityAssessment, PROMPT, purpose="fast")
    assert len(first.prompts) == 1, "no repair retry and no SDK retry after a stall"
    assert caught.value.failures[0].startswith("anthropic:fast-model: StalledError: no answer")


def test_the_node_deadline_cuts_the_chain_short(
    install_models: InstallModels, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(llm, "NODE_DEADLINE_S", ATTEMPT)  # the first stall spends it all
    install_models([HANG], [VALID])
    node = bounded(lambda state: structured_call(ClarityAssessment, PROMPT, purpose="fast"))
    began = time.monotonic()
    with pytest.raises(StructuredCallError) as caught:
        node({})
    assert time.monotonic() - began < ATTEMPT + 0.3
    assert caught.value.failures[-1] == (
        "openai:fallback-model: skipped, the node's model deadline was spent"
    )


def test_the_run_deadline_counts_from_approval() -> None:
    now = 1_000.0
    assert node_deadline({}, now) == now + NODE
    assert node_deadline({"approved_at": now - 0.5}, now) == now - 0.5 + RUN
    assert node_deadline({"approved_at": now - 10}, now) < now, "spent: models are skipped"


def test_every_model_stalling_after_approval_pauses_within_the_run_deadline(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    hangs: list[Any] = [HANG] * 12
    install_models([CLEAR, PLAN, *hangs], hangs)
    fake_search(30)
    graph = new_graph()
    paused = start(graph)
    began = time.monotonic()
    result = resume(graph, paused, "approve")
    elapsed = time.monotonic() - began
    assert elapsed < RUN + 0.5, f"approval to the pause took {elapsed:.2f}s"
    assert pause_kind(result) == "analysis_failed", "no brief from ads nobody analysed"
    assert result["__interrupt__"][0].value["message"].endswith("(the AI models are at capacity).")
    notes = result["tech_notes"]
    assert notes[0].startswith("Search model failed, so the plan was run directly")
    assert "StalledError" in notes[1], "the analysis stall is reported"


def test_a_stalled_brief_writer_ends_in_a_template_brief_with_its_reasons(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    install_models([CLEAR, PLAN, search(), analyse_or_write(skills=["SQL"]), HANG], [HANG])
    fake_search(30)
    graph = new_graph()
    result = resume(graph, start(graph), "approve")
    notes = result["brief"].run_notes.technical.notes
    assert "Brief built from templates because no model wrote a valid brief" in " ".join(notes)
    attempts = [note for note in notes if note.startswith("Attempt:")]
    assert len(attempts) == 2
    assert all("StalledError: no answer within" in note for note in attempts)
