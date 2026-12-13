"""analyse_batch, merge and compute_metrics as nodes, plus the full fan-out on 250 postings."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_core.messages import BaseMessage

from scout.nodes.analyse_batch import BatchTask, analyse_batch
from scout.nodes.compute_metrics import compute_metrics, run_currency
from scout.nodes.merge import merge
from scout.schemas import BatchExtraction, DroppedSkill, HiringRequest, Posting, SearchPlan
from scout.sources.adzuna import parse_postings
from scout.sources.search import SearchResult
from tests.fakes import InstallModels, InstallSearch, extract_all, make_postings
from tests.test_graph import CLEAR, PLAN, new_graph, resume, search, start

FIXTURE = Path(__file__).parent / "fixtures" / "adzuna" / "aef7492f86fcec2d.json"


def task(postings: list[Posting], number: int = 1, count: int = 1) -> BatchTask:
    return BatchTask(postings=postings, batch_number=number, batch_count=count,
                     role="Data Analyst", location="Bangalore")  # fmt: skip


def item(pid: str, **fields: Any) -> dict[str, Any]:
    return {"posting_id": pid, "is_relevant": True, **fields}


# ---------------------------------------------------------------------------
# analyse_batch
# ---------------------------------------------------------------------------
def test_batch_keeps_one_item_per_posting_and_reports_the_missing(
    install_models: InstallModels,
) -> None:
    postings = make_postings(3, "p")
    reply = {"items": [item("p-0", skills=["SQL", "UPI"]), item("p-0"), item("ghost"),
                       item("p-2")]}  # fmt: skip
    install_models([reply])
    update = analyse_batch(task(postings, 2, 4))
    batch = update["batch_results"][0]
    assert [i.posting_id for i in batch.items] == ["p-0", "p-2"]
    assert batch.items[0].skills == ["SQL"], "verified against the posting text"
    assert update["dropped_skills"] == [DroppedSkill(posting_id="p-0", skill="UPI")]
    assert update["tech_notes"] == [
        "Batch 2/4: 1 posting(s) not analysed (the model returned no result for them)."
    ]
    assert "warnings" not in update, "merge tells the client; the batch note is technical"


def test_a_failed_batch_is_reported_with_its_cause(install_models: InstallModels) -> None:
    install_models([ConnectionError("down")], [ConnectionError("down")] * 5)
    update = analyse_batch(task(make_postings(3, "p")))
    assert update["batch_results"] == [BatchExtraction(items=[])]
    assert update["tech_notes"][0].startswith("Batch 1/1: 3 posting(s) not analysed (")
    assert "ConnectionError: down" in update["tech_notes"][0]


# ---------------------------------------------------------------------------
# merge and compute_metrics
# ---------------------------------------------------------------------------
def test_merge_keeps_relevant_and_reports_everything_else() -> None:
    postings = {p.id: p for p in make_postings(4, "p")}
    batch = BatchExtraction.model_validate(
        {"items": [item("p-0"), item("p-1", is_relevant=False), item("p-2"), item("p-0")]}
    )
    update = merge(
        {
            "postings": postings,
            "batch_results": [batch],
            "dropped_skills": [DroppedSkill(posting_id="p-2", skill="UPI")],
        }
    )
    assert list(update["extractions"]) == ["p-0", "p-2"]
    assert update["irrelevant_ids"] == ["p-1"]
    assert update["warnings"] == [
        "1 of 4 postings could not be analysed and was left out of every figure (posting p-3).",
        "1 posting(s) judged to be a different role were excluded (postings p-1).",
    ]
    assert update["tech_notes"] == [
        "Dropped 1 extracted skill(s) across 1 posting(s) because the posting text does not "
        "name them: UPI."
    ]


def test_merge_with_nothing_fetched_is_empty_not_an_error() -> None:
    assert merge({}) == {
        "extractions": {},
        "irrelevant_ids": [],
        "unanalysed_ids": [],
        "warnings": [],
        "tech_notes": [],
    }


def test_currency_follows_the_approved_plan() -> None:
    plan = SearchPlan(title_variants=["x"], location="London", country_code="gb", rationale="r")
    request = HiringRequest(raw_text="x", currency="INR")
    assert run_currency({"plan": plan, "request": request}) == "GBP"
    assert run_currency({"request": request}) == "INR"


def test_compute_metrics_on_nothing_still_produces_metrics() -> None:
    plan = SearchPlan(title_variants=["x"], location="Pune", country_code="in", rationale="r")
    update = compute_metrics({"plan": plan, "request": HiringRequest(raw_text="x")})
    metrics = update["metrics"]
    assert metrics.demand.relevant_count == 0
    assert metrics.confidence["compensation"].level == "Low"
    assert metrics.outlook.label is None
    assert len(metrics.assumptions) == 5, "no snippet postings, so no snippet caveat"


# ---------------------------------------------------------------------------
# Through the graph: more than 200 postings, and a failing batch
# ---------------------------------------------------------------------------
def synthetic_250() -> list[Posting]:
    """The 50 fixture postings, five times over with distinct ids: 5 batches of 50."""
    record = json.loads(FIXTURE.read_text())
    real, _ = parse_postings(record["response"]["results"], "data analyst")
    return [p.model_copy(update={"id": f"{p.id}-{copy}"}) for copy in range(5) for p in real]


def failing_for(posting_id: str) -> Any:
    ok = extract_all()

    def reply(messages: list[BaseMessage]) -> Any:
        if f"### posting_id: {posting_id}\n" in str(messages[-1].content):
            raise ConnectionError("batch down")
        return ok(messages)

    return reply


def run_250(install_models: InstallModels, fake_search: InstallSearch, extract: Any) -> Any:
    postings = synthetic_250()
    fake_search(SearchResult(postings=postings, raw_count=250))
    primary, _ = install_models(
        [CLEAR, PLAN, search(), *[extract] * 5], [ConnectionError("down")] * 20
    )
    graph = new_graph()
    return primary, resume(graph, start(graph), "approve"), postings


def test_250_postings_run_as_five_batches_of_fifty(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    primary, result, _ = run_250(install_models, fake_search, extract_all())
    batch_prompts = [p for p in primary.prompts if "postings follow" in str(p[-1].content)]
    assert sorted(str(p[-1].content).count("### posting_id:") for p in batch_prompts) == [50] * 5
    assert result["metrics"].demand.relevant_count == 250
    assert result["metrics"].pay.sample_size == 30, "6 listed salaries x 5 copies"
    assert result["metrics"].confidence["demand"].level == "High"


def test_one_failing_batch_loses_only_its_postings(
    install_models: InstallModels, fake_search: InstallSearch
) -> None:
    postings = synthetic_250()
    lost = postings[60].id  # in batch 2
    _, result, _ = run_250(install_models, fake_search, failing_for(lost))
    assert len(result["extractions"]) == 200
    assert lost not in result["extractions"]
    assert result["metrics"].demand.relevant_count == 200
    assert any(
        n.startswith("Batch 2/5: 50 posting(s) not analysed (") for n in result["tech_notes"]
    )
    assert any(n.startswith("50 of 250 postings could not be analysed") for n in result["warnings"])
