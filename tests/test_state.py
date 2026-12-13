"""Tests for scout.state: the postings reducer and that LangGraph can read the state schema."""

from __future__ import annotations

import operator
import typing

from langgraph.graph import StateGraph

from scout.schemas import Posting
from scout.state import ScoutState, merge_postings


def _posting(posting_id: str, title: str = "Data Analyst") -> Posting:
    return Posting(id=posting_id, title=title)


def test_merge_postings_unions_by_id() -> None:
    merged = merge_postings({"a": _posting("a")}, {"b": _posting("b")})
    assert sorted(merged) == ["a", "b"]


def test_merge_postings_dedupes_repeat_ids_keeping_latest() -> None:
    """The same posting returned by two title variants must be counted once."""
    merged = merge_postings({"a": _posting("a", "old")}, {"a": _posting("a", "new")})
    assert len(merged) == 1
    assert merged["a"].title == "new"


def test_merge_postings_handles_empty_sides() -> None:
    assert merge_postings({}, {}) == {}
    assert list(merge_postings({}, {"a": _posting("a")})) == ["a"]


def test_merge_postings_does_not_mutate_inputs() -> None:
    left = {"a": _posting("a")}
    merge_postings(left, {"b": _posting("b")})
    assert list(left) == ["a"]


def test_accumulating_fields_use_expected_reducers() -> None:
    """Parallel Send branches and log fields must merge, not overwrite."""
    hints = typing.get_type_hints(ScoutState, include_extras=True)
    reducers = {
        name: hint.__metadata__[0] for name, hint in hints.items() if hasattr(hint, "__metadata__")
    }
    assert reducers == {
        "clarifications": operator.add,
        "assumptions": operator.add,
        "plan_edits": operator.add,
        "postings": merge_postings,
        "queries_run": operator.add,
        "searches": operator.add,
        "batch_results": operator.add,
        "analysis_failures": operator.add,
        "dropped_skills": operator.add,
        "extraction_cache_hits": operator.add,
        "warnings": operator.add,
        "tech_notes": operator.add,
        "models_used": operator.add,
    }


def test_langgraph_accepts_state_schema() -> None:
    """State uses postponed annotations; LangGraph must still resolve every field."""
    graph = StateGraph(ScoutState)
    assert set(typing.get_type_hints(ScoutState)) <= set(graph.channels)
