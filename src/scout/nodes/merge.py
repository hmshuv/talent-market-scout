"""merge node: combine parallel batch extractions and drop postings judged irrelevant.

Why: a single joined view of postings + extractions is what the metrics are computed from.
Pure Python over state, so it cannot fail the run: lost and excluded postings are counted
and reported in the run notes instead.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from scout.progress import report
from scout.schemas import DroppedSkill, PostingExtraction
from scout.state import ScoutState

STALLED_SHARE = 0.5
"""Analysis has stalled when more than this share of the fetched ads went unanalysed. Why:
a brief from fewer than half the ads describes whichever ads the models got through, not the
search's sample, and a retry is cheap (the ads are saved; only model calls are repeated)."""

DROPPED_SKILL_EXAMPLES = 5
"""Enough examples for a reviewer to judge whether drops were hallucinations or matcher misses."""


def dropped_skills_warning(dropped: Sequence[DroppedSkill]) -> str | None:
    """One run-level warning for every skill the posting text did not support.

    Why one: a per-posting warning would bury the run notes on a noisy batch, and the count
    across the run is what tells a reader how much the extractor over-reached.
    """
    if not dropped:
        return None
    postings = len({item.posting_id for item in dropped})
    examples = list(dict.fromkeys(item.skill for item in dropped))
    shown = ", ".join(examples[:DROPPED_SKILL_EXAMPLES])
    more = (
        f" and {len(examples) - DROPPED_SKILL_EXAMPLES} more"
        if len(examples) > DROPPED_SKILL_EXAMPLES
        else ""
    )
    return (
        f"Dropped {len(dropped)} extracted skill(s) across {postings} posting(s) because the "
        f"posting text does not name them: {shown}{more}."
    )


def _unanalysed_warning(unanalysed: Sequence[str], total: int) -> list[str]:
    if not unanalysed:
        return []
    count = len(unanalysed)
    verb, noun = ("was", "posting") if count == 1 else ("were", "postings")
    return [
        f"{count} of {total} postings could not be analysed and {verb} left out of every "
        f"figure ({noun} {', '.join(unanalysed)})."
    ]


def analysis_stalled(unanalysed: int, fetched: int) -> bool:
    """All or most fetched ads unanalysed: pause with Retry analysis instead of a brief."""
    return fetched > 0 and unanalysed > fetched * STALLED_SHARE


def merge(state: ScoutState) -> dict[str, Any]:
    """One verified extraction per posting; keep the ones the LLM judged relevant.

    When analysis stalled, no caveat is written: the run pauses and says so itself, and a
    retry's merge writes the caveats for whatever is still unanalysed then.
    """
    postings = state.get("postings", {})
    analysed: dict[str, PostingExtraction] = {}
    for batch in state.get("batch_results", []):
        for item in batch.items:
            if item.posting_id in postings:
                analysed.setdefault(item.posting_id, item)
    relevant = {pid: item for pid, item in analysed.items() if item.is_relevant}
    irrelevant = [pid for pid, item in analysed.items() if not item.is_relevant]
    unanalysed = [pid for pid in postings if pid not in analysed]
    if analysis_stalled(len(unanalysed), len(postings)):
        report("merge", f"Only {len(analysed)} of {len(postings)} postings analysed")
        return {"extractions": relevant, "irrelevant_ids": irrelevant, "unanalysed_ids": unanalysed}
    warnings = _unanalysed_warning(unanalysed, len(postings))
    if irrelevant:
        warnings.append(
            f"{len(irrelevant)} posting(s) judged to be a different role were excluded "
            f"(postings {', '.join(irrelevant)})."
        )
    dropped = dropped_skills_warning(state.get("dropped_skills", []))
    report("merge", f"{len(relevant)} relevant postings of {len(postings)} fetched")
    return {
        "extractions": relevant,
        "irrelevant_ids": irrelevant,
        "unanalysed_ids": unanalysed,
        "warnings": warnings,
        "tech_notes": [dropped] if dropped is not None else [],
    }
