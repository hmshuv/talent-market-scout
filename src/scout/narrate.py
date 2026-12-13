"""The agent's narration: one plain sentence per trace event, built from the event's own data.

Why templates in code and no model: the narration is shown while the run works, so it must
cost nothing and never state something the event doesn't hold. Each sentence uses only the
fields its event carries (counts, places, the model's own rationale); model names, timings,
cache keys and raw arguments stay in the event for the "Technical details" view. An event
with nothing a client needs to read returns None and is shown only there.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from scout.schemas import COUNTRY_SEARCH_NAMES

Row = Mapping[str, Any]

STARTS: dict[str, str] = {
    "intake": "Reading your request.",
    "plan": "Planning the searches.",
    "analyse_batch": "Reading the postings for skills, pay, level and work mode.",
    "compute_metrics": "Computing every figure in code from the postings.",
    "write_brief": "Writing the brief and checking every number against the computed figures.",
    "render": "Saving the brief and its evidence.",
}
"""What a step is doing, said as it starts. Steps that only wait or route say nothing."""

FALLBACKS: dict[str, str] = {
    "slow": "The first model was slow, so a backup model took over.",
    "quota": "The first model's quota is used up for now, so a backup model took over.",
    "busy": "The first model was at capacity, so a backup model took over.",
    "invalid": "The first model's answer didn't pass our checks, so a backup model took over.",
}
"""Why a backup model answered (llm.FALLBACK_REASONS). A failure with no backup after it is
technical only: the step's own fallback (template brief, direct search) says what happened."""


def _plural(count: int, word: str) -> str:
    return f"{count} {word}" if count == 1 else f"{count} {word}s"


def _quoted(titles: list[str]) -> str:
    quoted = [f"'{title}'" for title in titles]
    return quoted[0] if len(quoted) == 1 else ", ".join(quoted[:-1]) + " and " + quoted[-1]


def _place(args: Row) -> str:
    country = COUNTRY_SEARCH_NAMES.get(args.get("country", ""), str(args.get("country", "")))
    scope, location = args.get("location_scope"), args.get("location", "")
    if scope == "country":
        place = f"all of {country}"
    elif scope == "region":
        place = f"the state or region of {location}, {country}"
    else:
        place = f"{location}, {country}"
    return place + (", remote roles only" if args.get("remote") else "")


def _search(row: Row) -> str | None:
    args = row.get("args") or {}
    if row.get("tool") != "search_jobs" or not args.get("title_variants"):
        return None
    days = args.get("max_days_old", 30)
    return (
        f"Searched for {_quoted(list(args['title_variants']))} in {_place(args)}, "
        f"posted in the last {days} days."
    )


def _found(row: Row) -> str:
    found = f"Found {_plural(int(row.get('postings', 0)), 'new posting')}"
    duplicates = int(row.get("duplicates", 0))
    if duplicates:
        found += f" after removing {_plural(duplicates, 'duplicate')} listed on two sources"
    return f"{found}; {row.get('relevant', 0)} of {row.get('total', 0)} so far match the role."


def _reading(row: Row) -> str | None:
    if row.get("cache") != "extraction":
        return None
    reused, todo = len(row.get("hits", [])), len(row.get("misses", []))
    if not reused:
        return f"Reading {_plural(todo, 'posting')}."
    if not todo:
        every = "The posting was" if reused == 1 else f"All {reused} postings were"
        return f"{every} read on an earlier run, so those readings are reused."
    were = "was" if reused == 1 else "were"
    return (
        f"Reading {_plural(todo, 'posting')}; {reused} {were} read on an earlier run, "
        "so those readings are reused."
    )


def _ask(row: Row) -> str:
    reasons = [str(reason).rstrip(".") for reason in row.get("reasons", []) if reason]
    if reasons:
        return f"I need one more detail before searching: {reasons[0]}."
    topics = " and ".join(row.get("topics", [])) or "request"
    return f"I need to know the {topics} before searching."


TEMPLATES: dict[str, Callable[[Row], str | None]] = {
    "start": lambda row: STARTS.get(str(row.get("node"))),
    "tool": _search,
    "found": _found,
    "cache": _reading,
    "ask": _ask,
    "reasoning": lambda row: str(row.get("message") or "") or None,
    "scope": lambda row: str(row.get("message") or "") or None,
    "broaden": lambda row: f"Too few matching postings, so the search was {row.get('message')}.",
    "fallback": lambda row: FALLBACKS.get(str(row.get("reason"))),
    "retry": lambda row: (
        "Asked the model to fix its answer."
        if row.get("model")
        else "The job source didn't answer, so the search was retried."
    ),
    "tool_rejected": lambda _: "A search outside the approved plan was refused.",
}
"""Event kind -> its sentence. Kinds not listed (model calls and failures, finish, memory)
are technical only."""


def narrate(row: Row) -> str | None:
    """The sentence for a trace event, or None when it holds nothing for a client."""
    template = TEMPLATES.get(str(row.get("event")))
    return template(row) if template else None
