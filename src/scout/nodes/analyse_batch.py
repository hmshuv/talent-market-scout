"""analyse_batch node: the fast model extracts per-posting fields for one batch of postings.

Why: batches of at most EXTRACT_BATCH_SIZE postings and EXTRACT_BATCH_TOKENS (measured: 50
snippets in ~10s on Flash-Lite) keep each call inside its time limit, context and rate limits,
and run in parallel via Send. The model's output is
then checked against the postings (verify_extraction) before anything reaches state, and
every posting that did not come back analysed is recorded, never silently lost. Postings
extracted before (same prompt version and model) are read from the extraction cache and not
sent to the model, so a rerun gives the same figures at no LLM cost.
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Sequence
from typing import Any, TypedDict

from langchain_core.messages import BaseMessage

from scout.config import EXTRACT_BATCH_TOKENS, get_settings
from scout.llm import BatchOutcome, batched_structured_call, split_to_fit
from scout.progress import report
from scout.prompts.analyse_batch import build_extraction_messages
from scout.schemas import (
    AnalysisFailure,
    BatchExtraction,
    Posting,
    PostingExtraction,
    verify_extraction,
)
from scout.tools.extraction_cache import get_extraction_cache, prompt_version
from scout.trace import emit

logger = logging.getLogger(__name__)


class BatchTask(TypedDict):
    """What fan_out sends to one analyse_batch branch (not the graph state)."""

    postings: list[Posting]
    batch_number: int
    batch_count: int
    role: str
    location: str
    approved_at: float | None
    """When the plan was approved: the batch's model calls share the run's deadline."""
    attempt: int
    """0 for the first analysis, then +1 per Retry analysis (tags analysis_failures)."""


def batches(
    postings: Sequence[Posting], size: int, role: str, location: str
) -> list[list[Posting]]:
    """Fetch-order batches of at most ``size`` postings whose extraction request fits
    EXTRACT_BATCH_TOKENS, so a batch of full-text ads is split rather than stalling a model."""

    def build(items: Sequence[Posting]) -> list[BaseMessage]:
        return build_extraction_messages(role, location, items)

    by_count = [list(postings[i : i + size]) for i in range(0, len(postings), size)]
    return [
        chunk
        for group in by_count
        for chunk in split_to_fit(group, build, BatchExtraction, EXTRACT_BATCH_TOKENS)
    ]


def _first_per_posting(
    results: Sequence[BatchExtraction], batch_ids: set[str]
) -> list[PostingExtraction]:
    """One item per posting of this batch: unknown ids and repeats are discarded."""
    seen: set[str] = set()
    items = []
    for result in results:
        for item in result.items:
            if item.posting_id in batch_ids and item.posting_id not in seen:
                seen.add(item.posting_id)
                items.append(item)
    return items


def _model_labels() -> list[str]:
    """Cache lookup order: an item an earlier model in the chain extracted wins."""
    return [spec.label for spec in get_settings().chain("fast")]


def _cached(
    postings: Sequence[Posting], version: str
) -> tuple[dict[str, PostingExtraction], list[str]]:
    """Cached items for the batch; a cache failure costs only the saving, never the run."""
    try:
        ids = [posting.id for posting in postings]
        return get_extraction_cache().get_many(ids, version, _model_labels()), []
    except (sqlite3.Error, OSError, ValueError) as exc:
        logger.warning("Extraction cache read failed: %s", exc)
        return {}, [f"Extraction cache unavailable ({exc}); postings were sent to the model."]


def _store(outcome: BatchOutcome[BatchExtraction], batch_ids: set[str], version: str) -> list[str]:
    """Save each new item under the model that produced it (results align with models_used)."""
    try:
        for result, model in zip(outcome.results, outcome.models_used, strict=True):
            items = [item for item in result.items if item.posting_id in batch_ids]
            get_extraction_cache().put_many(items, version, model)
    except (sqlite3.Error, OSError) as exc:
        logger.warning("Extraction cache write failed: %s", exc)
        return [f"Could not save extractions to the cache ({exc})."]
    return []


def analyse_batch(state: BatchTask) -> dict[str, Any]:
    """Extract, verify, and account for every posting in the batch (state is the Send payload)."""
    postings = state["postings"]
    label = f"batch {state['batch_number']}/{state['batch_count']}"
    version = prompt_version(state["role"], state["location"])
    cached, warnings = _cached(postings, version)
    todo = [posting for posting in postings if posting.id not in cached]
    emit(
        "cache",
        f"Extraction: {len(cached)} hits, {len(todo)} misses",
        cache="extraction",
        hits=list(cached),
        misses=[p.id for p in todo],
    )
    report("analyse_batch", f"Analysing {label} ({len(todo)} postings, {len(cached)} cached)")

    def build(items: Sequence[Posting]) -> list[BaseMessage]:
        return build_extraction_messages(state["role"], state["location"], items)

    outcome: BatchOutcome[BatchExtraction] = BatchOutcome([], [], [], 0)
    if todo:
        outcome = batched_structured_call(BatchExtraction, todo, build, purpose="fast")
        warnings += _store(outcome, {posting.id for posting in todo}, version)
    by_id = {posting.id: posting for posting in postings}
    from_cache = BatchExtraction(items=list(cached.values()))
    items = _first_per_posting([from_cache, *outcome.results], set(by_id))
    order = {posting.id: i for i, posting in enumerate(postings)}
    items.sort(key=lambda item: order[item.posting_id])  # same order cached or not
    verified = verify_extraction(BatchExtraction(items=items), by_id)
    returned = {item.posting_id for item in items}
    missing = [posting.id for posting in postings if posting.id not in returned]
    warnings += verified.warnings
    failures = []
    if missing:
        failed = outcome.failed_items and outcome.failures
        cause = "; ".join(outcome.failures) if failed else "the model returned no result for them"
        warnings.append(f"{label.capitalize()}: {len(missing)} posting(s) not analysed ({cause}).")
        failures.append(
            AnalysisFailure(attempt=state.get("attempt", 0), capacity=outcome.at_capacity)
        )
    report("analyse_batch", f"Finished {label}: {len(returned)} analysed")
    return {
        "analysis_failures": failures,
        "batch_results": [verified.batch],
        "dropped_skills": verified.dropped_skills,
        "models_used": outcome.models_used,
        "extraction_cache_hits": len(cached),
        "tech_notes": warnings,
    }
