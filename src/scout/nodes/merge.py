"""merge node: combine parallel batch extractions and drop postings judged irrelevant.

Why: a single joined view of postings + extractions is what the metrics are computed from."""

from __future__ import annotations

from collections.abc import Sequence

from scout.schemas import DroppedSkill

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
