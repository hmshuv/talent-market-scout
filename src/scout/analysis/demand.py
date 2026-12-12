"""Demand metrics: how many postings, how fresh, from how many employers, for which levels.

Why: demand is the first thing a client asks ("is anyone hiring this?"). Every figure is a
count over relevant postings and carries the ids that make it up.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from datetime import datetime
from typing import TypedDict

import numpy as np

from scout.schemas import Counted, DemandMetrics, Posting, PostingExtraction

AGE_WINDOWS_DAYS = (7, 14, 30)
"""Week, fortnight, month: the windows recruiters use to talk about how fresh demand is."""
AGE_ASSUMPTION = (
    "Posting ages are counted from the newest posting in the sample, so a replayed recording "
    "gives the same figures on any day."
)
TOP_EMPLOYERS = 5
"""Five names fit in one sentence of the brief and show whether a few firms dominate."""
DOMINANT_LEVEL_SHARE = 0.60
"""A level held by 60%+ of postings that state one shapes the pay median enough to mention."""
LEVEL_NAMES = {"mid": "Mid-level"}
"""Title words for levels whose label is not one; the rest are capitalised ('Senior')."""


def level_name(label: str) -> str:
    """The word a job title uses for a level: 'senior' -> 'Senior', 'mid' -> 'Mid-level'."""
    return LEVEL_NAMES.get(label, label.capitalize())


def share(part: int, whole: int) -> float:
    return part / whole if whole else 0.0


def counted(label: str, ids: list[str], base: int) -> Counted:
    return Counted(label=label, count=len(ids), share=share(len(ids), base), evidence_ids=ids)


def group_ids(ids: Iterable[str], key: Callable[[str], str | None]) -> dict[str, list[str]]:
    """Posting ids grouped by key, skipping ids whose key is None; insertion order kept."""
    groups: dict[str, list[str]] = defaultdict(list)
    for posting_id in ids:
        label = key(posting_id)
        if label is not None:
            groups[label].append(posting_id)
    return dict(groups)


def ranked(groups: Mapping[str, list[str]], base: int, limit: int | None = None) -> list[Counted]:
    """Largest groups first; ties broken by label so output is stable."""
    order = sorted(groups.items(), key=lambda item: (-len(item[1]), item[0].casefold()))
    return [counted(label, ids, base) for label, ids in order[:limit]]


def _ages(postings: Mapping[str, Posting]) -> tuple[datetime | None, dict[str, float]]:
    """Age in days of each dated posting, measured from the newest posting in the sample.

    The newest posting stands for 'now' so that replayed recordings give the same figures
    on any day; in a live run it is within a day of the fetch.
    """
    created = {pid: p.created for pid, p in postings.items() if p.created is not None}
    if not created:
        return None, {}
    as_of = max(created.values())
    return as_of, {pid: (as_of - when).total_seconds() / 86_400 for pid, when in created.items()}


class _Freshness(TypedDict):
    as_of: datetime | None
    dated_count: int
    posted_within: list[Counted]
    median_age_days: float | None


class _Employers(TypedDict):
    unique_employers: int
    unknown_employer_count: int
    top_employers: list[Counted]
    top5_employer_share: float


def _freshness(postings: Mapping[str, Posting]) -> _Freshness:
    as_of, ages = _ages(postings)
    windows = [
        counted(f"last {days} days", [pid for pid, age in ages.items() if age <= days], len(ages))
        for days in AGE_WINDOWS_DAYS
    ]
    median = float(np.median(list(ages.values()))) if ages else None
    return _Freshness(
        as_of=as_of, dated_count=len(ages), posted_within=windows, median_age_days=median
    )


def _employer_key(posting: Posting) -> str | None:
    name = " ".join((posting.company or "").split())
    return name.casefold() or None


def _employers(postings: Mapping[str, Posting]) -> _Employers:
    by_key = group_ids(postings, lambda pid: _employer_key(postings[pid]))
    display = {key: (postings[ids[0]].company or "").strip() for key, ids in by_key.items()}
    named = {display[key]: ids for key, ids in by_key.items()}
    top = ranked(named, len(postings), TOP_EMPLOYERS)
    unknown = len(postings) - sum(len(ids) for ids in by_key.values())
    return _Employers(
        unique_employers=len(by_key),
        unknown_employer_count=unknown,
        top_employers=top,
        top5_employer_share=share(sum(item.count for item in top), len(postings)),
    )


def dominant_seniority(seniority: Mapping[str, list[str]]) -> Counted | None:
    """The level most postings that state one ask for, if it holds >= DOMINANT_LEVEL_SHARE.

    'any' means the posting states no level, so it is outside the base: 16 senior of 21
    postings that state a level is dominant even when 29 more state none.
    """
    stated = {level: ids for level, ids in seniority.items() if level != "any"}
    base = sum(len(ids) for ids in stated.values())
    top = ranked(stated, base, 1)
    return top[0] if top and top[0].share >= DOMINANT_LEVEL_SHARE else None


def demand_metrics(
    postings: Mapping[str, Posting],
    extractions: Mapping[str, PostingExtraction],
    market_size: int | None = None,
    market_query: str | None = None,
) -> DemandMetrics:
    """Demand over the relevant postings (the keys of extractions)."""
    relevant = {pid: postings[pid] for pid in extractions if pid in postings}
    base = len(relevant)
    seniority = group_ids(relevant, lambda pid: extractions[pid].seniority)
    work_mode = group_ids(relevant, lambda pid: extractions[pid].work_mode)
    return DemandMetrics(
        relevant_count=base,
        evidence_ids=list(relevant),
        seniority_mix=ranked(seniority, base),
        work_mode_mix=ranked(work_mode, base),
        market_size=market_size,
        market_query=market_query if market_size is not None else None,
        dominant_seniority=dominant_seniority(seniority),
        **_freshness(relevant),
        **_employers(relevant),
    )
