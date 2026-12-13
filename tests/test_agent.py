"""Exercise model-independent resolution, durable resumes and bounded, traced tools."""

import json
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage

from scout import cli, memory
from scout.brief.facts import build_facts, quotable_texts
from scout.brief.grounding import allowed_values, ungrounded_figures
from scout.durable import durable_graph, restore
from scout.knowledge import hints, lookup_place, variants
from scout.nodes.fetch import _search_plan
from scout.nodes.intake import intake
from scout.schemas import HiringRequest, Posting, SearchPlan
from scout.sources.dedupe import signature
from scout.state import ScoutState
from scout.ui import runner
from tests.fakes import InstallModels, InstallSearch
from tests.test_graph import CLEAR, EXTRACTION, PLAN, VAGUE, assessment, search


def test_known_places_and_neighbourhoods() -> None:
    assert lookup_place("NYC")["currency"] == "USD"
    assert lookup_place("Gurugram")["region"] == "Haryana"
    assert lookup_place("Cambridge") is None
    assert lookup_place("Delhi, US") is None

    def key(place: str) -> str:
        return signature(Posting(id="1", title="Analyst", location=place))

    assert key("Richmond Town, Bangalore") == key("Bengaluru, Karnataka")
    assert hints("SDE-3 WFH India")["seniority"] == "senior"
    assert "business intelligence analyst" in variants("Data Analyst")


def test_cache_normalisation_and_independent_eval(install_models: InstallModels) -> None:
    model, _ = install_models([assessment(False, ["Country?"], role=None), CLEAR])

    def request(text: str) -> ScoutState:
        return {"request": HiringRequest(raw_text=text)}

    a = intake(request("DevOps"))
    b = intake(request("  devops "))
    assert a["request"].role == b["request"].role == "DevOps Engineer"
    assert b["models_used"] == []
    assert "DevOps Engineer" in model.prompts[0][-1].content
    assert len(model.prompts) == 1
    intake(request("devops"), use_cache=False)
    assert len(model.prompts) == 2


def test_resume_and_country_preference_across_restarts(install_models: InstallModels) -> None:
    install_models([VAGUE, CLEAR, PLAN, VAGUE, PLAN])
    config = runner.new_run_config(user_id="alice")
    first = runner.step(durable_graph(), runner.start("Data Analyst"), config, print)
    graph = durable_graph()
    assert restore(graph, config).pause == first.pause
    other = runner.new_run_config(user_id="bob", thread_id=config["configurable"]["thread_id"])
    with pytest.raises(ValueError, match="No paused"):
        restore(graph, other)
    resumed = runner.step(
        graph, runner.answer(first.pause, {"answers": ["India"], "remember": True}), config, print
    )
    assert resumed.pause.kind == "approve_plan"
    second = runner.step(
        durable_graph(), runner.start("devops"), runner.new_run_config(user_id="alice"), print
    )
    assert second.pause.kind == "approve_plan"
    assert "used saved preference: India" in second.values["assumptions"]
    assert memory.profile(graph.store, "bob")["prefs"] == {}
    assert memory.profile(graph.store, "alice", reset=True)["prefs"] == {}


def test_recall_suggests_but_still_asks(install_models: InstallModels) -> None:
    vague = assessment(True, country_code="us", location="Texas")
    install_models([vague, assessment(True, role="Software Engineer", country_code="us"), PLAN])
    graph = durable_graph()
    config = runner.new_run_config(user_id="alice")
    text = "Engineer, Texas"
    a = runner.step(graph, runner.start(text), config, print)
    runner.step(
        graph,
        runner.answer(a.pause, {"answers": ["Software Engineer", "Whole state"], "remember": True}),
        config,
        print,
    )
    b = runner.step(graph, runner.start(text), runner.new_run_config(user_id="alice"), print)
    assert b.pause.kind == "clarify"
    assert b.pause.payload["options"][0][0] == "Software Engineer"


def _turn(*names: str) -> AIMessage:
    return AIMessage(
        content="", tool_calls=[{"id": str(i), "name": n, "args": {}} for i, n in enumerate(names)]
    )


def test_six_steps_across_fetches(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    install_models(
        [_turn("lookup_location", "title_variants", "recall_past_run", "lookup_location"), search()]
    )
    jobs = fake_search(30)
    plan = SearchPlan.model_validate(PLAN | {"location": "Bangalore"})
    result, _ = _search_plan(plan, "one", 2)
    assert result.steps == 6
    assert len(jobs.searches) == 1
    exhausted, _ = _search_plan(plan, "one", result.steps)
    assert exhausted.steps == 6
    assert len(jobs.searches) == 1
    assert "Tool limit" in exhausted.warnings[0]


def test_snapshot_trace_and_grounding(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    fake_search(32, 40)
    install_models([CLEAR, PLAN, search(), *EXTRACTION])
    first = cli.run(durable_graph(), "Data Analyst, Bangalore", lambda _: "")
    assert "no earlier run to compare" in first["metrics"].assumptions
    install_models([PLAN, search(), *EXTRACTION])
    second = cli.run(durable_graph(), "Data Analyst, Bangalore", lambda _: "")
    facts = build_facts(second["metrics"])
    text = facts["trend.sample"].text
    assert "32 to 40" in text
    assert text in second["brief_markdown"]
    allowed = allowed_values(quotable_texts(facts))
    assert not ungrounded_figures(text, allowed)
    assert ungrounded_figures("9999 postings", allowed)
    trace = json.loads((Path(second["output_dir"]) / "trace.json").read_text())
    assert {e["event"] for e in trace} >= {"memory_read", "memory_write", "model", "tool", "cache"}
    assert {e["invocation"] for e in trace if e["event"] == "start"} == {
        e["invocation"] for e in trace if e["event"] == "finish" and e["latency_ms"] >= 0
    }
    assert any(e.get("hit") and e.get("space") == "runs" for e in trace)
    assert any(e.get("hit") and e.get("cache") == "intake" for e in trace)
    assert sum(e.get("credits", 0) for e in trace) == 0


def test_profile_fields_and_explicit_override(install_models: InstallModels) -> None:
    model, _ = install_models([CLEAR, PLAN, assessment(True, role="Nurse"), PLAN])
    graph = durable_graph()

    def plan(text: str) -> runner.Step:
        return runner.step(
            graph, runner.start(text), runner.new_run_config(user_id="tester"), print
        )

    plan("I usually hire Senior Data Analyst, India, WFH. By default display INR, use Adzuna")
    prefs = memory.profile(graph.store, "tester")["prefs"]
    assert prefs == {
        "seniority": "senior",
        "work_mode": "remote",
        "country_code": "in",
        "currency": "INR",
        "sources": ["adzuna"],
    }
    second = plan("junior nurse, Austin")
    assert second.values["request"].seniority == "junior"
    assert second.values["request"].work_mode == "remote"
    assert second.values["request"].currency == "USD"
    assert second.values["preferred_sources"] == ["adzuna"]
    assert len(model.prompts) == 4


def test_cli_preference_reset_without_provider_keys(capsys: pytest.CaptureFixture[str]) -> None:
    store = memory.open_store(Path(".cache/memory.sqlite"))
    memory.write(store, ("prefs", "local"), "current", {"country_code": "in"})
    assert cli.main(["--memory", "show"]) == 0
    assert json.loads(capsys.readouterr().out)["prefs"] == {"country_code": "in"}
    assert cli.main(["--memory", "reset"]) == 0
    assert json.loads(capsys.readouterr().out)["prefs"] == {}


def test_version_and_answers_separate_intake_entries(monkeypatch: pytest.MonkeyPatch) -> None:
    from scout.schemas import QA
    from scout.tools import intake_cache

    k = intake_cache.key("devops", [], "one")
    assert k != intake_cache.key("devops", [], "two")
    assert k != intake_cache.key("devops", [QA(question="Where?", answer="US")], "one")
    monkeypatch.setattr(intake_cache, "version", lambda: "changed")
    assert k != intake_cache.key("DevOps", [], "one")


def test_tool_arguments_cannot_escalate_target_or_profile(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    turn = _turn("recall_past_run", "search_jobs")
    turn.tool_calls[0]["args"] = {"user_id": "somebody-else"}
    turn.tool_calls[1]["args"] = search(target_postings=500)
    install_models([turn])
    jobs = fake_search(10)
    result, _ = _search_plan(SearchPlan.model_validate(PLAN | {"location": "Bangalore"}), "one")
    assert result.steps == 1
    assert jobs.searches[0].target_postings == 100
    assert "plan-bound" in result.warnings[0]
    assert "approved posting target" in result.warnings[1]


def test_refine_does_not_save_even_with_default_language(monkeypatch, tmp_path):
    store = memory.open_store(tmp_path / "profile.sqlite")
    monkeypatch.setattr(memory, "context", lambda: (store, "alice", "one"))
    req = HiringRequest(raw_text="Always remote, India", work_mode="remote", country_code="in")
    memory.defaults(req, [], remember=True, refine=True)
    assert memory.profile(store, "alice")["prefs"] == {}
