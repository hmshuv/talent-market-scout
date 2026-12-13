"""The compiled graph end to end: real interrupts and checkpoints, scripted LLM and search.

Covers the required paths: clear request, clarify then resume, vague answers ending in a stop
notice, LLM down, plan approval with and without edits, broadening capped at 2, API down,
progress events, and a replay run on the committed synthetic Adzuna fixture.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import respx
from langchain_core.messages import AIMessage

from scout.config import EXTRACT_BATCH_TOKENS
from scout.graph import build_graph, fan_out, memory_checkpointer, route_after_fetch
from scout.llm import estimate_tokens
from scout.nodes.clarify import NO_ANSWER
from scout.nodes.intake import UNAVAILABLE
from scout.nodes.stop import MISSING_COUNTRY, NO_POSTINGS
from scout.prompts.analyse_batch import build_extraction_messages
from scout.schemas import BatchExtraction, HiringRequest, MarketBrief, Posting, SearchPlan
from scout.sources.adzuna import FIXTURES_DIR
from scout.sources.search import SearchResult
from tests.fakes import (
    InstallModels,
    InstallSearch,
    analyse_or_write,
    make_postings,
)

RAW = "data analyst bangalore"
FAST = "anthropic:fast-model"
CONFIG: Any = {"configurable": {"thread_id": "t1"}}
REPO_FIXTURE = Path(__file__).parent / "fixtures" / "adzuna" / "aef7492f86fcec2d.json"


def assessment(clear: bool, questions: list[str] | None = None, **parsed: Any) -> dict[str, Any]:
    """A scripted intake reply; its questions ask about the location."""
    return {
        "is_clear": clear,
        "ambiguities": [] if clear else ["location missing"],
        "questions": [{"about": "location", "text": q} for q in questions or []],
        "parsed": {"raw_text": RAW, **parsed},
    }


CLEAR = assessment(True, role="Data Analyst", location="Bangalore", country_code="in")
VARIANTS = ["data analyst", "business intelligence analyst"]
EXTRACTION = [analyse_or_write(skills=["SQL"])] * 7
"""Appended to every script: a reply per extraction batch and one for the brief draft."""
QUALITY = "anthropic:quality-model"


def search(days: int = 30, location: str = "Bangalore", **extra: Any) -> dict[str, Any]:
    """The search_jobs arguments a well-behaved model chooses for the approved plan."""
    return {
        "title_variants": VARIANTS, "location": location, "country": "in",
        "max_days_old": days, "target_postings": 100, **extra,
    }  # fmt: skip


VAGUE = assessment(False, ["Which city?"], role="Data Analyst")
PLAN = {
    "title_variants": ["data analyst", "business intelligence analyst"],
    "location": "Bengaluru",  # the LLM 'corrects' the city; code pins it back
    "country_code": "in",
    "max_days_old": 30,
    "target_postings": 100,
    "rationale": "Same job under two common titles.",
}


def start(graph: Any, raw: str = RAW) -> dict[str, Any]:
    return graph.invoke({"request": HiringRequest(raw_text=raw)}, CONFIG)  # type: ignore[no-any-return]


def resume(graph: Any, paused: dict[str, Any], value: Any) -> dict[str, Any]:
    """Answer the pending pause the way clients must: keyed by interrupt id."""
    from langgraph.types import Command

    pause = paused["__interrupt__"][0]
    return graph.invoke(Command(resume={pause.id: value}), CONFIG)  # type: ignore[no-any-return]


def pause_kind(result: dict[str, Any]) -> str:
    return str(result["__interrupt__"][0].value["kind"])


def new_graph() -> Any:
    return build_graph(checkpointer=memory_checkpointer())


# ---------------------------------------------------------------------------
# Intake, clarify and the stop notice
# ---------------------------------------------------------------------------
def test_clear_request_plans_pauses_for_approval_then_fetches(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    install_models([CLEAR, PLAN, search(), *EXTRACTION])
    searcher = fake_search(50)
    graph = new_graph()
    paused = start(graph)
    assert pause_kind(paused) == "approve_plan"
    proposed = paused["__interrupt__"][0].value["plan"]
    assert proposed["location"] == "Bangalore"
    assert proposed["title_variants"] == ["data analyst", "business intelligence analyst"]
    assert searcher.searches == [], "nothing is fetched before approval"

    result = resume(graph, paused, "approve")
    assert "__interrupt__" not in result
    assert len(result["postings"]) == 50
    assert (result["raw_fetched_count"], result["relevant_count"]) == (50, 50)
    assert result.get("broaden_attempts", 0) == 0
    assert result["models_used"] == [FAST] * 4 + [QUALITY], "4 fast calls, then the brief"
    assert result["warnings"] == []
    assert result["queries_run"] == [
        "Model call 1: search_jobs(title_variants=['data analyst', 'business intelligence "
        "analyst'], location='Bangalore', country='in', max_days_old=30, target_postings=100)",
        "fake query",
    ]


def test_clarify_then_resume_reaches_plan(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    primary, _ = install_models([VAGUE, CLEAR, PLAN, search(), *EXTRACTION])
    fake_search(40)
    graph = new_graph()
    paused = start(graph, "data analyst")
    assert pause_kind(paused) == "clarify"
    assert paused["__interrupt__"][0].value["questions"] == [
        "Where should we search? India · US · UK"
    ]

    paused = resume(graph, paused, ["Bangalore"])
    assert pause_kind(paused) == "approve_plan"
    assert "A: Bangalore" in str(primary.prompts[1][-1].content)
    result = resume(graph, paused, "approve")
    assert result["clarify_rounds"] == 1
    assert len(result["postings"]) == 40


def test_vague_answers_end_with_a_stop_notice_after_two_rounds(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    install_models([VAGUE, VAGUE, VAGUE, *EXTRACTION])
    searcher = fake_search()
    graph = new_graph()
    paused = resume(graph, start(graph, "data analyst"), ["Atlantis"])
    result = resume(graph, paused, [""])
    assert "__interrupt__" not in result, "no third question"
    notice = result["stop_notice"]
    assert notice.reason == "still_unclear"
    assert notice.understood == ["Role: Data Analyst"]
    assert [(qa.answer, qa.about) for qa in notice.answers] == [
        ("Atlantis", "location"), (NO_ANSWER, "location"),
    ]  # fmt: skip
    assert notice.missing == [MISSING_COUNTRY]
    assert notice.example_requests == []  # the isolated directory has no recordings
    assert searcher.searches == []


def test_a_vague_place_answer_searches_the_whole_country(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    """'not sure' about the place is never asked again: country-wide, with the assumption."""
    install_models([VAGUE, VAGUE, PLAN, search(location="India"), *EXTRACTION])
    searcher = fake_search(40)
    graph = new_graph()
    paused = resume(graph, start(graph, "data analyst"), ["not sure"])
    assert pause_kind(paused) == "approve_plan"
    plan = paused["__interrupt__"][0].value["plan"]
    assert (plan["location"], plan["location_scope"]) == ("India", "country")
    result = resume(graph, paused, "approve")
    assert searcher.searches[0].location_scope == "country"
    assert result["brief"].location == "India (country-wide)"
    assert result["brief"].run_notes.assumptions[0] == (
        "No country was named ('not sure'), so all of India was searched."
    )


INTERN = assessment(
    True, role="AI Engineer", location="India", location_scope="country", country_code="in",
    seniority="intern", work_mode="remote",
)  # fmt: skip
ASKS_COUNTRY = assessment(
    False, ["Where should we search? India · US · UK"], role="AI Engineer", work_mode="remote"
)


def test_remote_intern_answered_india_plans_a_remote_country_wide_search(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    """The reported bug: 'AI Engineer remote intern + PPO', answered 'India', must plan a
    remote, country-wide intern search, not ask for a city."""
    intern_plan = PLAN | {"title_variants": ["ai engineer intern", "machine learning intern"]}
    install_models([ASKS_COUNTRY, INTERN, intern_plan])
    fake_search()
    graph = new_graph()
    paused = start(graph, "AI Engineer remote intern + PPO")
    assert pause_kind(paused) == "clarify"
    paused = resume(graph, paused, ["India"])
    assert pause_kind(paused) == "approve_plan", "no second question"
    plan = SearchPlan.model_validate(paused["__interrupt__"][0].value["plan"])
    assert plan.place == "India (country-wide, remote)"
    assert plan.title_variants == ["ai engineer intern", "machine learning intern"]
    assert graph.get_state(CONFIG).values["request"].preferences == ["pre-placement offer (PPO)"]


def test_llm_down_at_intake_ends_with_a_stop_notice(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    install_models([ConnectionError("down"), *EXTRACTION], [ConnectionError("down")])
    fake_search()
    result = start(new_graph())
    notice = result["stop_notice"]
    assert notice.reason == "models_unavailable"
    assert "busy or out of quota" in notice.message
    assert notice.example_requests == [RAW], "the same request, to try again"
    assert result["warnings"] == [UNAVAILABLE]
    assert result["tech_notes"][0].startswith("Intake model failed: No valid ClarityAssessment")


# ---------------------------------------------------------------------------
# Plan and approval
# ---------------------------------------------------------------------------
def test_plan_llm_down_falls_back_to_the_requested_title(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    one_variant = search(title_variants=["data analyst"])
    install_models(
        [CLEAR, ConnectionError("down"), one_variant, *EXTRACTION], [ConnectionError("down")]
    )
    fake_search(50)
    graph = new_graph()
    paused = start(graph)
    assert paused["__interrupt__"][0].value["plan"]["title_variants"] == ["data analyst"]
    result = resume(graph, paused, None)
    assert result["warnings"] == ["Only the requested title was searched (no related titles)."]
    assert result["tech_notes"][0].startswith("Planning model failed: No valid SearchPlan")
    assert len(result["postings"]) == 50


def test_plan_edits_are_applied_logged_and_searched(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    install_models([CLEAR, PLAN, search(60, title_variants=["data analyst"])])
    searcher = fake_search(50)
    graph = new_graph()
    result = resume(graph, start(graph), {"max_days_old": "60", "title_variants": ["data analyst"]})
    searched = searcher.searches[0]
    assert (searched.max_days_old, searched.title_variants) == (60, ["data analyst"])
    assert result["plan_edits"] == [
        "max_days_old: 30 -> 60",
        "title_variants: ['data analyst', 'business intelligence analyst'] -> ['data analyst']",
    ]


def test_invalid_plan_edits_are_ignored_with_warnings(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    install_models([CLEAR, PLAN, search(), *EXTRACTION])
    searcher = fake_search(50)
    graph = new_graph()
    result = resume(graph, start(graph), {"max_days_old": 999, "colour": "red"})
    assert searcher.searches[0].max_days_old == 30
    assert result.get("plan_edits", []) == []
    assert result["warnings"][0] == "Ignored unknown plan field(s): colour."
    assert result["warnings"][1].startswith("Ignored plan edits (max_days_old: Input should be")


# ---------------------------------------------------------------------------
# Fetch and the broaden loop
# ---------------------------------------------------------------------------
def approved_run(install_models: InstallModels, *fetch_turns: Any) -> dict[str, Any]:
    """Clear request, plan approved as proposed; one scripted model turn per fetch."""
    install_models([CLEAR, PLAN, *fetch_turns, *EXTRACTION])
    graph = new_graph()
    return resume(graph, start(graph), "approve")


def two_calls(*calls: dict[str, Any]) -> AIMessage:
    """A model turn with several search_jobs calls."""
    tool_calls = [
        {"name": "search_jobs", "args": args, "id": f"c{number}"}
        for number, args in enumerate(calls)
    ]
    return AIMessage(content="", tool_calls=tool_calls)


def test_model_may_split_variants_across_calls(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    searcher = fake_search(30, 10)
    turn = two_calls(
        search(title_variants=["data analyst"]),
        search(title_variants=["business intelligence analyst"], target_postings=50),
    )
    result = approved_run(install_models, turn)
    assert [args.title_variants for args in searcher.searches] == [
        ["data analyst"],
        ["business intelligence analyst"],
    ]
    assert searcher.searches[1].target_postings == 50
    assert len(result["postings"]) == 40
    assert result["queries_run"][2].startswith(
        "Model call 2: search_jobs(title_variants=['business"
    )


def test_invalid_and_off_plan_calls_become_warnings(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    searcher = fake_search(40)
    turn = two_calls(
        {"title_variants": "data analyst"},  # missing fields, wrong type
        search(location="Mumbai"),  # outside the approved plan
        search(title_variants=["data scientist"]),
        {**search(), "max_days_old": 365},
        search(),
        search(),  # repeats: nothing left to search
    )
    turn.tool_calls.append({"name": "delete_everything", "args": {}, "id": "x"})
    result = approved_run(install_models, turn)
    assert len(searcher.searches) == 1
    notes = result["tech_notes"]
    assert notes[0].startswith(
        "Ignored a search_jobs call with invalid arguments (title_variants: Input should be"
    )
    assert "location='Mumbai'" in notes[1]
    assert notes[1].endswith("it searches outside the approved plan.")
    assert notes[2].endswith("it searches outside the approved plan.")
    assert notes[3].endswith("country or recency differs from the plan.")
    assert notes[4] == "Ignored a call to unknown tool 'delete_everything'."
    assert len(notes) == 5
    assert result["warnings"] == [], "how the model misbehaved is not the client's concern"


def test_no_tool_call_falls_back_to_the_plan(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    searcher = fake_search(40)
    result = approved_run(install_models, "I would search for data analysts.")
    assert searcher.searches[0].title_variants == VARIANTS
    assert result["queries_run"][0].startswith("Direct search (plan): search_jobs(")
    assert result["tech_notes"] == [
        "The model made no usable search_jobs call, so the plan was run directly."
    ]


def test_search_model_down_falls_back_to_the_plan(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    install_models([CLEAR, PLAN, ConnectionError("down"), *EXTRACTION], [ConnectionError("down")])
    searcher = fake_search(40)
    graph = new_graph()
    result = resume(graph, start(graph), "approve")
    assert len(searcher.searches) == 1
    assert result["tech_notes"][0].startswith("Search model failed, so the plan was run directly")
    assert len(result["tech_notes"]) == 1


def test_model_skipping_a_variant_is_reported(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    fake_search(40)
    result = approved_run(install_models, search(title_variants=["data analyst"]))
    assert result["tech_notes"] == ["The model chose not to search: business intelligence analyst."]


def test_broaden_is_capped_at_two_and_reported(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    searcher = fake_search(5, 5, 5)
    result = approved_run(install_models, search(), search(90), search(90, "India"))
    searched = [(args.max_days_old, args.location) for args in searcher.searches]
    assert searched == [(30, "Bangalore"), (90, "Bangalore"), (90, "India")]
    assert result["broaden_attempts"] == 2
    assert len(result["postings"]) == 15
    assert result["warnings"] == [
        "Only 5 relevant postings (target 30): widened to postings from the last 90 days (was 30).",
        "Only 10 relevant postings (target 30): widened the search from Bangalore to all of India.",
        "Only 15 relevant postings after 2 of 2 broadening step(s) (target 30); figures from "
        "this sample carry lower confidence.",
    ]


def test_the_threshold_counts_relevant_titles_not_all_postings(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    """40 postings, but only 20 are analyst roles: the search broadens."""
    engineers = [Posting(id=f"e{i}", title="Data Engineer") for i in range(20)]
    mixed = SearchResult(postings=[*make_postings(20, "a"), *engineers], raw_count=40)
    fake_search(mixed, 15)
    result = approved_run(install_models, search(), search(90))
    assert (len(result["postings"]), result["relevant_count"]) == (55, 35)
    assert result["broaden_attempts"] == 1


def test_every_source_down_stops_gracefully_without_broadening(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    """Both sources down: no page was served, so a wider search would fail too. No brief of
    zeros: a stop notice that says why, with each source's error in the notes."""
    errors = [
        "Adzuna request for 'data analyst' failed after 3 tries: 503.",
        "JSearch request for 'data analyst' failed after 3 tries: 503.",
    ]
    searcher = fake_search(SearchResult(postings=[], warnings=errors))
    result = approved_run(install_models, search())
    assert len(searcher.searches) == 1
    notice = result["stop_notice"]
    assert notice.reason == "no_postings"
    assert notice.message.startswith("No brief was written: no job source")
    assert notice.missing == [NO_POSTINGS]
    assert "brief" not in result
    assert set(errors) <= set(result["tech_notes"])
    assert all(line.endswith(": no results available") for line in result["searches"])


def test_no_postings_after_broadening_stops(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    """Sources answered with nothing: broaden twice, then stop rather than write zeros."""
    searcher = fake_search(0, 0, 0)
    result = approved_run(install_models, search(), search(90), search(90, "India"))
    assert len(searcher.searches) == 3
    assert result["stop_notice"].reason == "no_postings"


def test_route_after_fetch_reads_only_state() -> None:
    plan = SearchPlan(
        title_variants=["data analyst"], location="India", location_scope="country",
        country_code="in", max_days_old=180, rationale="r",
    )  # fmt: skip
    plan_30 = plan.model_copy(update={"max_days_old": 30})
    some = {"p1": Posting(id="p1", title="Data Analyst")}
    answered = {"sources_answered": ["Adzuna"]}
    assert route_after_fetch({"plan": plan_30, "relevant_count": 29, "postings": some}, 50) == (
        "broaden"
    )
    assert route_after_fetch({"plan": plan_30, "postings": {}, **answered}, 50) == "broaden"
    assert route_after_fetch({"plan": plan_30, "postings": {}, "sources_answered": []}, 50) == (
        "stop"
    ), "every source down: a wider search would fail too"
    assert route_after_fetch({"plan": plan, "postings": {}, **answered}, 50) == "stop", (
        "nothing found and nothing left to widen"
    )


def test_fan_out_sends_one_branch_per_batch() -> None:
    plan = SearchPlan(title_variants=["data analyst"], location="Pune", country_code="in",
                      rationale="r")  # fmt: skip
    postings = {p.id: p for p in make_postings(120, "p")}
    state: Any = {"plan": plan, "relevant_count": 120, "postings": postings,
                  "request": HiringRequest(raw_text=RAW, role="Data Analyst")}  # fmt: skip
    sends = route_after_fetch(state, 50)
    assert isinstance(sends, list)
    assert [send.node for send in sends] == ["analyse_batch"] * 3
    assert [len(send.arg["postings"]) for send in sends] == [50, 50, 20]
    assert [(send.arg["batch_number"], send.arg["batch_count"]) for send in sends] == [
        (1, 3), (2, 3), (3, 3),
    ]  # fmt: skip
    assert sends[2].arg["postings"][-1].id == "p-119"
    assert (sends[0].arg["role"], sends[0].arg["location"]) == ("Data Analyst", "Pune")


def test_long_ads_are_split_into_smaller_parallel_batches() -> None:
    """47 full-text ads (~52K tokens in one request) stalled the fallback model; snippets
    still go 50 at a time, and every posting lands in exactly one batch, in fetch order."""
    plan = SearchPlan(title_variants=["data engineer"], location="Pune", country_code="in",
                      rationale="r")  # fmt: skip
    long_text = "Build and run Spark, Kafka and Airflow pipelines on AWS. " * 60
    postings = [p.model_copy(update={"description": long_text}) for p in make_postings(47, "j")]
    state: Any = {"plan": plan, "relevant_count": 47, "postings": {p.id: p for p in postings},
                  "request": HiringRequest(raw_text=RAW, role="Data Engineer")}  # fmt: skip
    sends = fan_out(state, 50)
    assert len(sends) > 1
    sent = [posting.id for send in sends for posting in send.arg["postings"]]
    assert sent == [posting.id for posting in postings]
    for send in sends:
        built = build_extraction_messages("Data Engineer", "Pune", send.arg["postings"])
        assert estimate_tokens(built, BatchExtraction) <= EXTRACT_BATCH_TOKENS
    assert {send.arg["batch_count"] for send in sends} == {len(sends)}


def test_an_intern_search_tells_extraction_the_level_and_the_place() -> None:
    plan = SearchPlan(
        title_variants=["ai engineer intern"],
        location="India",
        location_scope="country",
        remote=True,
        country_code="in",
        rationale="r",
    )
    state: Any = {
        "plan": plan,
        "relevant_count": 5,
        "postings": {"p": make_postings(1, "p")[0]},
        "request": HiringRequest(raw_text=RAW, role="AI Engineer", seniority="intern"),
    }
    (send,) = fan_out(state, 50)
    assert (send.arg["role"], send.arg["location"]) == (
        "AI Engineer (intern level)", "India (country-wide, remote)",
    )  # fmt: skip


# ---------------------------------------------------------------------------
# Progress events and the replay fixture
# ---------------------------------------------------------------------------
def test_every_step_streams_progress_events(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    install_models([CLEAR, PLAN, search(), *EXTRACTION])
    fake_search(50)
    graph = new_graph()
    events = list(
        graph.stream({"request": HiringRequest(raw_text=RAW)}, CONFIG, stream_mode="custom")
    )
    from langgraph.types import Command

    pause_id = graph.get_state(CONFIG).interrupts[0].id
    events += list(
        graph.stream(Command(resume={pause_id: "approve"}), CONFIG, stream_mode="custom")
    )
    assert [
        (event["node"], event["message"].split(":")[0]) for event in events if "event" not in event
    ] == [
        ("intake", "Reading the request"),
        ("intake", "Request understood"),
        ("plan", "Planning the search"),
        ("plan", "Proposed"),
        ("approve_plan", "Plan approved as proposed"),
        ("fetch", "Searching job sources"),
        ("fetch", "50 postings so far, 50 with a matching title"),
        ("analyse_batch", "Analysing batch 1/1 (50 postings, 0 cached)"),
        ("analyse_batch", "Finished batch 1/1"),
        ("merge", "50 relevant postings of 50 fetched"),
        ("compute_metrics", "Computing demand, pay and skills figures"),
        ("compute_metrics", "Outlook"),
        ("write_brief", "Writing the brief around the computed figures"),
        ("write_brief", "Brief written by anthropic"),
        ("render", "Saved the brief"),
    ]


def test_replay_run_on_the_recorded_fixture_makes_no_http_calls(
    install_models: InstallModels,
) -> None:
    """The real Adzuna client in replay mode, on the committed synthetic Bangalore fixture."""
    FIXTURES_DIR.mkdir(parents=True)
    shutil.copy(REPO_FIXTURE, FIXTURES_DIR / REPO_FIXTURE.name)
    with respx.mock(assert_all_mocked=True):  # any HTTP request would fail the test
        result = approved_run(install_models, search())
    assert (len(result["postings"]), result["relevant_count"]) == (50, 50)
    assert result["queries_run"][1] == (
        "Adzuna 'data analyst' in bangalore (in) page 1: 50 postings [fixture]"
    )
    assert result["tech_notes"][0].startswith(
        "No replay fixture for Adzuna 'business intelligence analyst' in bangalore"
    )
    assert result["searches"] == [
        "'data analyst' in Bangalore, India, posted in the last 30 days: 50 postings",
        "'business intelligence analyst' in Bangalore, India, posted in the last 30 days: "
        "no results available",
    ]
    markdown = result["brief_markdown"]
    client, technical = markdown.split("<details>")
    assert "No replay fixture" not in client
    assert "No replay fixture" in technical
    # ...and on to a rendered brief, every figure backed by fixture postings.
    brief = result["brief"]
    folder = Path(result["output_dir"])
    assert sorted(path.name for path in folder.iterdir()) == [
        "brief.json", "brief.md", "evidence.json", "metrics.json", "trace.json", "transcript.json",
    ]  # fmt: skip
    assert MarketBrief.model_validate_json((folder / "brief.json").read_text()) == brief
    assert (folder / "brief.md").read_text() == result["brief_markdown"]
    total = brief.insights[0]
    assert (total.source, total.market_total, total.posting_count) == ("api_count", 211, 50)
    assert (
        "We read 50 job ads; Adzuna lists 211 live ads for this search."
        in (result["brief_markdown"])
    )
    assert len(brief.bottom_line) == 3, "offer, difficulty and lead, built by code"
    cited = {pid for insight in brief.insights for pid in insight.evidence_ids}
    assert cited <= set(result["postings"])
    assert result["models_used"][-1] == QUALITY
