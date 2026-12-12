"""The extraction cache: a rerun on the same postings gives identical results with 0 LLM calls."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest

from scout.nodes import analyse_batch as analyse_module
from scout.nodes.analyse_batch import BatchTask, analyse_batch
from scout.schemas import Posting, PostingExtraction
from scout.tools.extraction_cache import ExtractionCache, prompt_version
from tests.fakes import InstallModels, extract_all, make_postings


def task(postings: list[Posting], role: str = "Data Analyst") -> BatchTask:
    return BatchTask(postings=postings, batch_number=1, batch_count=1, role=role,
                     location="Bangalore")  # fmt: skip


def test_a_rerun_reads_every_extraction_from_the_cache(install_models: InstallModels) -> None:
    postings = make_postings(4, "p")
    primary, _ = install_models([extract_all(skills=["SQL"], seniority="senior")])
    first = analyse_batch(task(postings))
    second = analyse_batch(task(postings))
    assert len(primary.prompts) == 1, "the second run made no LLM call"
    assert second["batch_results"] == first["batch_results"]
    assert (first["extraction_cache_hits"], second["extraction_cache_hits"]) == (0, 4)
    assert (first["models_used"], second["models_used"]) == (["anthropic:fast-model"], [])


def test_only_uncached_postings_go_to_the_model(install_models: InstallModels) -> None:
    primary, _ = install_models([extract_all(), extract_all()])
    analyse_batch(task(make_postings(2, "old")))
    update = analyse_batch(task([*make_postings(2, "old"), *make_postings(1, "new")]))
    assert "old-0" not in str(primary.prompts[1][-1].content)
    assert "new-0" in str(primary.prompts[1][-1].content)
    assert update["extraction_cache_hits"] == 2
    ids = [item.posting_id for item in update["batch_results"][0].items]
    assert ids == ["old-0", "old-1", "new-0"], "posting order, cached or not"


def test_a_different_role_is_a_different_prompt_version(install_models: InstallModels) -> None:
    """Relevance is judged against the searched role, so it is part of the cache key."""
    primary, _ = install_models([extract_all(), extract_all()])
    analyse_batch(task(make_postings(2, "p")))
    update = analyse_batch(task(make_postings(2, "p"), role="Business Analyst"))
    assert (len(primary.prompts), update["extraction_cache_hits"]) == (2, 0)
    assert prompt_version("Data Analyst", "Bangalore") == prompt_version(
        " data  analyst", "BANGALORE"
    )


def test_entries_are_kept_per_model_and_the_primary_wins(tmp_path: Path) -> None:
    cache = ExtractionCache(tmp_path / "x.sqlite")
    primary = PostingExtraction(posting_id="p", is_relevant=True, skills=["SQL"])
    fallback = PostingExtraction(posting_id="p", is_relevant=False)
    cache.put_many([fallback], "v1", "groq:m")
    cache.put_many([primary], "v1", "google:m")
    assert cache.get_many(["p"], "v1", ["google:m", "groq:m"]) == {"p": primary}
    assert cache.get_many(["p"], "v1", ["groq:m"]) == {"p": fallback}
    assert cache.get_many(["p"], "v2", ["google:m"]) == {}


def test_an_unreadable_cache_costs_the_saving_not_the_run(
    install_models: InstallModels, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken() -> Any:
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(analyse_module, "get_extraction_cache", broken)
    install_models([extract_all()])
    update = analyse_batch(task(make_postings(2, "p")))
    assert len(update["batch_results"][0].items) == 2
    assert update["tech_notes"][0] == (
        "Extraction cache unavailable (database is locked); postings were sent to the model."
    )
    assert "Could not save extractions to the cache (database is locked)." in update["tech_notes"]
