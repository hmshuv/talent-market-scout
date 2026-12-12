"""analyse_batch node: the fast model extracts per-posting fields for one batch of postings.

Why: batches of EXTRACT_BATCH_SIZE (measured: 50 postings in ~10s on Flash-Lite) keep each
call inside context and rate limits, and run in parallel via Send. The model's output is
then checked against the postings (verify_extraction) before anything reaches state, and
every posting that did not come back analysed is recorded, never silently lost.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, TypedDict

from langchain_core.messages import BaseMessage

from scout.llm import batched_structured_call
from scout.progress import report
from scout.prompts.analyse_batch import build_extraction_messages
from scout.schemas import BatchExtraction, Posting, PostingExtraction, verify_extraction


class BatchTask(TypedDict):
    """What fan_out sends to one analyse_batch branch (not the graph state)."""

    postings: list[Posting]
    batch_number: int
    batch_count: int
    role: str
    location: str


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


def analyse_batch(state: BatchTask) -> dict[str, Any]:
    """Extract, verify, and account for every posting in the batch (state is the Send payload)."""
    postings = state["postings"]
    label = f"batch {state['batch_number']}/{state['batch_count']}"
    report("analyse_batch", f"Analysing {label} ({len(postings)} postings)")

    def build(items: Sequence[Posting]) -> list[BaseMessage]:
        return build_extraction_messages(state["role"], state["location"], items)

    outcome = batched_structured_call(BatchExtraction, postings, build, purpose="fast")
    by_id = {posting.id: posting for posting in postings}
    items = _first_per_posting(outcome.results, set(by_id))
    verified = verify_extraction(BatchExtraction(items=items), by_id)
    returned = {item.posting_id for item in items}
    missing = [posting.id for posting in postings if posting.id not in returned]
    warnings = list(verified.warnings)
    if missing:
        failed = outcome.failed_items and outcome.failures
        cause = "; ".join(outcome.failures) if failed else "the model returned no result for them"
        warnings.append(f"{label.capitalize()}: {len(missing)} posting(s) not analysed ({cause}).")
    report("analyse_batch", f"Finished {label}: {len(returned)} analysed")
    return {
        "batch_results": [verified.batch],
        "dropped_skills": verified.dropped_skills,
        "models_used": outcome.models_used,
        "warnings": warnings,
    }
